"""Bounded extraction of filmmaking principles from one public YouTube video.

Usage (from the repository root):
  .venv/Scripts/python.exe -B spikes/32_filmmaking_knowledge/education.py \
    --model gemini-4-hydrogen --key 3 --video 8q4X2vDRfRk --duration 479 \
      --source-id ED-camera-blocking
  Add --dry-run to print the planned model, key selector, video and single-request count
  without reading a key or contacting Google. Each non-dry invocation makes one request;
  429/503 and all other failures are recorded without automatic retry.

The source transport and key loader are reused from Spike31. Only public YouTube URLs and
this fixed extraction prompt are sent. Output contains concise paraphrased craft notes,
never raw response text or transcript excerpts, and all writes use ProjectRoot.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import math
import re
import sys
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orchestrator.platform.containment import ProjectRoot

_SPIKE31_PATH = ROOT / "spikes" / "31_viral_horror_study" / "analyze.py"
_spec = importlib.util.spec_from_file_location("shotwright_spike31_analyze", _SPIKE31_PATH)
if _spec is None or _spec.loader is None:
    raise RuntimeError("Spike31 Gemini transport is unavailable")
_spike31 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_spike31)

PROMPT = """Watch and listen to the complete public video. Extract 1–8 concise, useful
filmmaking lessons that the video teaches or demonstrates. For each, explain the principle,
the demonstrated choices, applicable conditions, alternatives, errors or exceptions, and any
visible validation. Include parameter choices only when stated or shown. Put the educator's
explicit reasoning in expert_reasoning with reasoning_status explicit_instruction and cite an
instructional dialogue or on-screen-text signature. Put your own reasoning there only with
reasoning_status model_inference. Use null and not_stated when no reasoning is supportable.
Attach timestamped evidence signatures: each signature must identify its
evidence type (visual, audio, dialogue, on_screen_text, or editing), timestamp in seconds,
and a short paraphrased observation that supports the lesson. Separate what is directly
observed from what you infer. The transfer_to_blender_filmcraft field is always an
inference, clearly flagged as such, and should be null if no useful transfer is supported.

Use null or empty arrays for unknown or unsupported information. Paraphrase everything:
do not provide a transcript, quoted excerpts, dialogue wording, or unverifiable tools,
settings, credentials, or production claims. Do not invent timestamps or claim validation
that is not visible or audible. Timestamps must be finite seconds from video start and
within the supplied runtime. Keep the response concise and return only the requested JSON.

Known inspected runtime: {duration_seconds} seconds."""

S = {"type": "STRING", "nullable": True}
N = {"type": "NUMBER"}
EVIDENCE_TYPES = ("visual", "audio", "dialogue", "on_screen_text", "editing")


def _enum(values: tuple[str, ...]) -> dict[str, Any]:
    return {"type": "STRING", "format": "enum", "enum": list(values)}


def _obj(**props: dict[str, Any]) -> dict[str, Any]:
    return {"type": "OBJECT", "properties": props, "required": list(props)}


EVIDENCE_SCHEMA = _obj(
    timestamp_s=N,
    evidence_type=_enum(EVIDENCE_TYPES),
    observation={"type": "STRING"},
)
ENTRY_SCHEMA = _obj(
    principle=S,
    expert_reasoning=S,
    reasoning_status=_enum(("explicit_instruction", "model_inference", "not_stated")),
    demonstrated_choices_or_observations=S,
    demonstrated_parameters={"type": "ARRAY", "items": {"type": "STRING"}},
    conditions=S,
    alternatives={"type": "ARRAY", "items": {"type": "STRING"}},
    errors_or_exceptions={"type": "ARRAY", "items": {"type": "STRING"}},
    validation=S,
    evidence_signatures={"type": "ARRAY", "items": EVIDENCE_SCHEMA},
    transfer_to_blender_filmcraft=S,
    transfer_is_inference={"type": "BOOLEAN"},
)
SCHEMA = _obj(entries={"type": "ARRAY", "items": ENTRY_SCHEMA})
SCHEMA_SHA256 = hashlib.sha256(
    json.dumps(SCHEMA, sort_keys=True, separators=(",", ":")).encode("utf-8")
).hexdigest()
_VIDEO_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")
_SOURCE_ID = re.compile(r"^ED-[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")


def validate_entries(payload: object, duration: int) -> list[str]:
    """Return validation failures for extracted lesson structure and evidence timestamps."""
    errors: list[str] = []
    if not isinstance(payload, dict):
        return ["response must be a JSON object"]
    entries = payload.get("entries")
    if not isinstance(entries, list) or not 1 <= len(entries) <= 8:
        return ["entries must contain 1–8 structured lessons"]
    for i, entry in enumerate(entries):
        prefix = f"entries[{i}]"
        if not isinstance(entry, dict):
            errors.append(f"{prefix} must be an object")
            continue
        for field in ("principle", "demonstrated_choices_or_observations"):
            if not isinstance(entry.get(field), str) or not entry[field].strip():
                errors.append(f"{prefix}.{field} must be a nonempty supported statement")
        for field in ("conditions", "validation", "transfer_to_blender_filmcraft"):
            value = entry.get(field)
            if value is not None and not isinstance(value, str):
                errors.append(f"{prefix}.{field} must be text or null")
        for field in ("demonstrated_parameters", "alternatives", "errors_or_exceptions"):
            values = entry.get(field)
            if not isinstance(values, list) or any(not isinstance(x, str) for x in values):
                errors.append(f"{prefix}.{field} must be an array of paraphrased strings")
        if entry.get("transfer_is_inference") is not True:
            errors.append(f"{prefix} transfer must be explicitly flagged as inference")
        status, reasoning = entry.get("reasoning_status"), entry.get("expert_reasoning")
        if status == "not_stated":
            if reasoning is not None:
                errors.append(f"{prefix} unstated reasoning must be null")
        elif status not in ("explicit_instruction", "model_inference") or not isinstance(reasoning, str) or not reasoning.strip():
            errors.append(f"{prefix} must provide correctly classified reasoning")
        signatures = entry.get("evidence_signatures")
        if not isinstance(signatures, list) or not signatures:
            errors.append(f"{prefix}.evidence_signatures must contain timestamped support")
            continue
        for j, signature in enumerate(signatures):
            sp = f"{prefix}.evidence_signatures[{j}]"
            if not isinstance(signature, dict):
                errors.append(f"{sp} must be an object")
                continue
            timestamp = signature.get("timestamp_s")
            if (isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)) or
                    not math.isfinite(timestamp) or timestamp < 0 or timestamp > duration):
                errors.append(f"{sp}.timestamp_s must be finite and within the video runtime")
            if signature.get("evidence_type") not in EVIDENCE_TYPES:
                errors.append(f"{sp}.evidence_type must explicitly attribute the evidence")
            if not isinstance(signature.get("observation"), str) or not signature["observation"].strip():
                errors.append(f"{sp}.observation must be concise paraphrased evidence")
        if status == "explicit_instruction" and not any(
            isinstance(s, dict) and s.get("evidence_type") in ("dialogue", "on_screen_text") for s in signatures
        ):
            errors.append(f"{prefix} explicit reasoning requires spoken or written instructional evidence")
    return errors


def _safe_id(value: str, pattern: re.Pattern[str], label: str) -> str:
    if not pattern.fullmatch(value):
        raise ValueError(f"{label} has invalid format")
    return value


def run(args: argparse.Namespace) -> int:
    video_id = _safe_id(args.video, _VIDEO_ID, "YouTube video ID")
    source_id = _safe_id(args.source_id, _SOURCE_ID, "source ID")
    if type(args.duration) is not int or args.duration <= 0:
        raise ValueError("--duration must be a positive integer runtime in seconds")
    if not re.fullmatch(r"gemini-[A-Za-z0-9][A-Za-z0-9.-]*", args.model):
        raise ValueError("--model must be a Gemini model identifier")
    public_url = f"https://www.youtube.com/watch?v={video_id}"
    print(f"model={args.model} key=GEMINI_KEY_{args.key} video={video_id} "
          f"duration={args.duration}s requests=1")
    if args.dry_run:
        print("dry-run: no key loaded and no request sent")
        return 0

    prompt = PROMPT.format(duration_seconds=args.duration)
    prompt_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    root = ProjectRoot(ROOT)
    directory = "_work/filmmaking-knowledge/education"
    directory_path = root.resolve(directory)
    stem = f"{source_id}-{video_id}"
    for candidate in sorted(directory_path.glob(stem + "*.json")):
        relative_candidate = f"{directory}/{candidate.name}"
        try:
            existing = json.loads(root.read_text(relative_candidate))
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if (isinstance(existing, dict) and existing.get("valid") is True and
                existing.get("source_id") == source_id and existing.get("video_id") == video_id and
                existing.get("prompt_sha256") == prompt_sha and
                existing.get("schema_sha256") == SCHEMA_SHA256 and
                existing.get("duration_seconds") == args.duration and
                existing.get("model") == args.model):
            print(f"reusing verified receipt: {relative_candidate}")
            return 0
    key = _spike31.load_key(args.key)
    requested = dt.datetime.now(dt.timezone.utc)
    try:
        result = _spike31.analyze(key, args.model, video_id, prompt=prompt, schema=SCHEMA)
    except Exception as exc:
        # Exception text can contain transport details; retain only the type, never secrets.
        result = {"error": {"kind": type(exc).__name__}}
    breakdown = result.get("breakdown") if isinstance(result, dict) else None
    validation = validate_entries(breakdown, args.duration) if "error" not in result else []
    if "error" not in result and result.get("finish_reason") != "STOP":
        validation.append("response did not end normally")
    valid = "error" not in result and not validation
    record: dict[str, Any] = {
        "source_id": source_id,
        "video_id": video_id,
        "public_url": public_url,
        "duration_seconds": args.duration,
        "model": args.model,
        "model_version": result.get("model_version"),
        "requested_utc": requested.isoformat(timespec="seconds"),
        "prompt_sha256": prompt_sha,
        "schema_sha256": SCHEMA_SHA256,
        "valid": valid,
    }
    if "error" in result:
        record["error"] = result["error"]
        record["request_seconds"] = result.get("seconds")
    else:
        # Deliberately omit raw_text so malformed output/transcripts are never persisted.
        record["entries"] = breakdown["entries"] if valid else None
        record["validation_errors"] = validation
        record["finish_reason"] = result.get("finish_reason")
        record["request_seconds"] = result.get("seconds")
    root.make_dir(directory)
    stamp = requested.strftime("%Y%m%dT%H%M%S.%fZ")
    relative = f"{directory}/{stem}-{stamp}-{uuid.uuid4().hex[:8]}.json"
    root.write_text(relative, json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False))
    print(f"{'valid' if valid else 'failed'}: {relative}")
    if not valid:
        if validation:
            print("validation: " + "; ".join(validation), file=sys.stderr)
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="explicit Gemini model identifier")
    parser.add_argument("--key", required=True, type=int, choices=range(1, 6),
                        help="explicit selector for GEMINI_KEY_1 through GEMINI_KEY_5")
    parser.add_argument("--video", required=True, help="one public YouTube video ID, never a URL")
    parser.add_argument("--duration", required=True, type=int,
                        help="known inspected runtime in whole seconds")
    parser.add_argument("--source-id", required=True, help="stable education source ID, e.g. ED-lighting")
    parser.add_argument("--dry-run", action="store_true", help="show request plan without loading key")
    args = parser.parse_args()
    try:
        return run(args)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
