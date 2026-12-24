"""Manifest composition and receipt persistence for FR-09 episode cuts."""

from __future__ import annotations

import hashlib
import json
import math
import re
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol

from PIL import ImageFont

from orchestrator.adapters.postprofile.profile import PostProfileSpec
from orchestrator.adapters.timeline.runner import TimelineAssemblyResult
from orchestrator.domain.base import ShotStatus
from orchestrator.domain.entities import (
    Asset,
    Episode,
    EpisodeOutput,
    Project,
    Script,
    Shot,
    ShotOutput,
    ShotOutputKind,
    Timeline,
    TimelineEntry,
)
from orchestrator.platform.errors import JobError, JobErrorKind
from orchestrator.platform.containment import ContainmentError
from orchestrator.platform.ffmpeg_identity import normalize_ffmpeg_identity
from orchestrator.service.compose import (
    compose_post_profile_spec,
    current_degraded_output,
    derive_postprofile_spec_for_shot,
)
from orchestrator.service.credits import (
    canonical_license,
    classify_asset_rights,
    collect_cut_credits_and_blockers,
    format_asset_credit_lines,
    is_verified_stable_audio_asset,
)
from orchestrator.store.json_store import ProjectStore, RecordNotFound, VersionConflict


class TimelineEncoder(Protocol):
    def run(
        self,
        *,
        timeline: Timeline,
        shot_outputs: dict[str, ShotOutput],
        profile: PostProfileSpec,
        output_relative: str,
        log_relative: str,
        font_relative: str | None = None,
        card_text_files: dict[int, tuple[str, int]] | None = None,
        narrative_duration_sec: float | None = None,
        shot_profiles: dict[str, PostProfileSpec] | None = None,
        clock_offset_seconds: float = 0.0,
        audio_sources: Sequence[str] = (),
    ) -> TimelineAssemblyResult: ...


def _default_edit_shot_order(
    store: ProjectStore,
    episode_id: str,
    *,
    episode_override: Episode | None = None,
    script_override: Script | None = None,
) -> tuple[Episode, tuple[str, ...]]:
    """Return the Episode and ordered shot_ids that ``assemble_episode`` uses by default."""
    episode = episode_override if episode_override is not None else store.load(Episode, episode_id)
    shot_ids = tuple(episode.shot_ids)
    if not shot_ids:
        raise _invalid(f"Episode {episode_id!r} has no shots to assemble")
    if len(set(shot_ids)) != len(shot_ids):
        raise _invalid(f"Episode {episode_id!r} contains duplicate shot ids")
    return episode, _ordered_shots(store, episode, shot_ids, script_override=script_override)


def first_cut_shot_id(
    store: ProjectStore,
    episode_id: str,
    *,
    timeline: Timeline | None = None,
    episode_override: Episode | None = None,
    script_override: Script | None = None,
) -> str | None:
    """Return the shot_id of the cut's first shot in timeline order.

    When ``timeline`` is provided, returns the ``ref`` of its earliest ``shot``
    entry by ``start_sec`` ascending (ties broken by ``entries`` list index;
    leading ``card`` or ``pause`` entries do not count), or ``None`` if the
    timeline has no ``shot`` entries. When ``timeline`` is ``None``, returns the
    first shot of the default edit that ``assemble_episode`` would assemble from
    the current ``Episode`` and ``Script`` manifests (ignoring any persisted
    ``Timeline``), or ``None`` when ``Episode.shot_ids`` is empty.
    """
    if timeline is not None:
        shot_entries = [
            (index, entry)
            for index, entry in enumerate(timeline.entries)
            if entry.type == "shot" and entry.ref
        ]
        if not shot_entries:
            return None
        _, first_entry = min(shot_entries, key=lambda item: (item[1].start_sec, item[0]))
        return first_entry.ref
    episode = episode_override if episode_override is not None else store.load(Episode, episode_id)
    if not episode.shot_ids:
        return None
    _, ordered_ids = _default_edit_shot_order(
        store,
        episode_id,
        episode_override=episode_override,
        script_override=script_override,
    )
    return ordered_ids[0]


def compose_timeline(
    store: ProjectStore, *, episode_id: str, audio_tracks: Sequence[str] = (),
) -> Timeline:
    """Build an ordered shot-only cut from the current Episode and Script manifests."""
    episode, ordered_ids = _default_edit_shot_order(store, episode_id)
    entries: list[TimelineEntry] = []
    cursor = 0.0
    for shot_id in ordered_ids:
        shot = store.load(Shot, shot_id, episode_id=episode_id)
        _require_assembly_status(shot)
        delivered = _delivered_output(store, shot)
        if delivered.frame_count is None or delivered.output_fps is None:
            raise _invalid(
                f"Shot {shot.shot_id!r} degraded output has no delivered frame timing; "
                "run degrade_media again"
            )
        duration_sec = delivered.frame_count / delivered.output_fps
        entries.append(TimelineEntry(
            type="shot", ref=shot_id, start_sec=cursor, duration_sec=duration_sec,
        ))
        cursor += duration_sec
    selected_audio_tracks = list(audio_tracks)
    _audio_asset_bindings(store, selected_audio_tracks)
    return Timeline(episode_id=episode_id, entries=entries, audio_tracks=selected_audio_tracks)


def assemble_episode(
    store: ProjectStore,
    encoder: TimelineEncoder,
    *,
    episode_id: str,
    timeline: Timeline | None = None,
    run_id: str | None = None,
    credit_card_duration_sec: float = 5.0,
    output_id: str | None = None,
    clock_offset_seconds: float = 0.0,
    audio_tracks: Sequence[str] | None = None,
) -> EpisodeOutput:
    """Persist the narrative cut and rights snapshot, encode appended credit cards, then receipt."""
    episode, episode_token = store.load_with_version(Episode, episode_id)
    cut = timeline or compose_timeline(
        store, episode_id=episode_id, audio_tracks=audio_tracks or (),
    )
    if timeline is not None and audio_tracks is not None:
        cut = cut.model_copy(update={"audio_tracks": list(audio_tracks)})
    cut = Timeline.model_validate(cut.model_dump(mode="python"))
    if cut.episode_id != episode_id:
        raise _invalid(
            f"Timeline episode_id {cut.episode_id!r} does not match requested episode {episode_id!r}"
        )
    _validate_timeline_shape(cut)
    outputs = _outputs_for_timeline(store, episode, cut)
    audio_asset_bindings = _audio_asset_bindings(store, cut.audio_tracks)
    # Keep the persisted Timeline narrative-only. Credit cards are an adapter render
    # extension over the exact selected Shot versions and never mutate that source.
    first_shot_id = first_cut_shot_id(store, episode_id, timeline=cut)
    selected_ids = tuple(dict.fromkeys(
        entry.ref for entry in cut.entries if entry.type == "shot" and entry.ref
    ))
    if first_shot_id is None or not selected_ids:
        raise _invalid(
            f"Timeline for episode {episode_id!r} has no shot entries; "
            "a cut requires at least one shot to define its delivery format"
        )
    selected_shots: list[Shot] = []
    for shot_id in selected_ids:
        delivered = outputs.get(shot_id)
        if delivered is None or delivered.kind is not ShotOutputKind.DEGRADED:
            raise _invalid(f"Timeline Shot {shot_id!r} has no pinned degraded receipt")
        selected_shots.append(store.load(
            Shot, shot_id, episode_id=episode_id, version=delivered.record_version,
        ))
    shot_derivations = {
        shot.shot_id: derive_postprofile_spec_for_shot(store, shot)
        for shot in selected_shots
    }
    first_camera = shot_derivations[first_shot_id][0]
    project = store.load(Project)
    profile = (
        shot_derivations[first_shot_id][1]
        if project.output_profile is None
        else compose_post_profile_spec(store, first_camera)
    )
    font_relative = (
        profile.identity.overlay.font_relative
        if profile.identity.overlay is not None else None
    )
    # Five seconds is a creator-facing presentation default, not a measured runtime limit.
    if not math.isfinite(credit_card_duration_sec) or credit_card_duration_sec <= 0:
        raise _invalid("credit_card_duration_sec must be finite and positive")
    if not math.isfinite(clock_offset_seconds) or clock_offset_seconds < 0:
        raise _invalid("clock_offset_seconds must be finite and nonnegative")

    shot_profiles = {
        shot_id: derivation[2]
        for shot_id, derivation in shot_derivations.items()
    }
    playback_overlay_fonts = _playback_overlay_font_bindings(
        store, selected_shots, shot_profiles=shot_profiles,
    )
    selected_deliveries = {
        shot.shot_id: outputs[shot.shot_id]
        for shot in selected_shots
    }
    credits, cut_blockers = collect_cut_credits_and_blockers(
        store, selected_shots, delivered_outputs=selected_deliveries,
    )
    credits = _include_audio_credits(store, credits, audio_asset_bindings)
    if cut_blockers:
        raise _invalid("episode has unsupported rights metadata: " + "; ".join(cut_blockers))

    # A queued job passes its own id so its caller can find exactly this cut.
    output_id = output_id or uuid.uuid4().hex
    run_id = run_id or uuid.uuid4().hex
    output_relative = f"episodes/{episode_id}/outputs/cuts/{output_id}.mp4"
    log_relative = f"episodes/{episode_id}/outputs/cuts/{output_id}-{run_id}.ffmpeg.log"
    render_cut = cut
    card_text_files: dict[int, tuple[str, int]] = {}
    credit_manifest_path: str | None = None
    credit_manifest_sha256: str | None = None
    generated_cards: list[dict[str, object]] = []
    credit_duration = 0.0
    required_entries = [row for row in credits["entries"] if row["publication_required"]]
    if required_entries:
        if not font_relative:
            raise _invalid("CC-BY-4.0 credit cards require a project-local delivery font")
        font_path = store._root.resolve(font_relative)
        cards = _credit_cards(required_entries, font_path, profile.storage_resolution)
        cursor = cut.total_duration_sec
        entries = list(cut.entries)
        for ordinal, (card_text, asset_ids, fontsize) in enumerate(cards, start=1):
            index = len(entries)
            relative_text_path = (
                f"episodes/{episode_id}/outputs/cuts/{output_id}.credit-card-{ordinal:03d}.txt"
            )
            store._root.write_text(relative_text_path, card_text)
            entries.append(TimelineEntry(
                type="card", ref=card_text, start_sec=cursor,
                duration_sec=credit_card_duration_sec,
            ))
            card_text_files[index] = (relative_text_path, fontsize)
            generated_cards.append({
                "index": index, "text_path": relative_text_path,
                "text_sha256": hashlib.sha256(card_text.encode("utf-8")).hexdigest(),
                "asset_ids": asset_ids, "duration_sec": credit_card_duration_sec,
                "fontsize": fontsize,
            })
            cursor += credit_card_duration_sec
        credit_duration = len(cards) * credit_card_duration_sec
        render_cut = Timeline(episode_id=episode_id, entries=entries)

    if (credits["entries"] or credits["publication_blockers"]
            or credits.get("external_masters")):
        credit_manifest_path = f"episodes/{episode_id}/outputs/cuts/{output_id}.credits.json"
        plain_text_path = f"episodes/{episode_id}/outputs/cuts/{output_id}.credits.txt"
        snapshot = {
            **credits,
            "narrative_duration_sec": cut.total_duration_sec,
            "credit_duration_sec": credit_duration,
            "total_duration_sec": cut.total_duration_sec + credit_duration,
            "generated_cards": generated_cards,
            "plain_text_path": plain_text_path,
        }
        snapshot_bytes = (json.dumps(snapshot, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
        # Snapshot and companion full attribution text are contained writes and precede
        # output receipt commitment. If later encoding fails, these retained artifacts
        # describe that attempted cut and no earlier receipt is replaced.
        store._root.write_bytes(credit_manifest_path, snapshot_bytes)
        store._root.write_text(plain_text_path, credits["plain_text"])
        credit_manifest_sha256 = hashlib.sha256(snapshot_bytes).hexdigest()

    with store.command():
        current_episode, current_episode_token = store.load_with_version(Episode, episode_id)
        if current_episode_token != episode_token or current_episode != episode:
            raise VersionConflict(
                f"episodes/{episode_id}/episode.json", episode_token,
                current_episode_token, current_episode,
            )
        try:
            persisted, timeline_token = store.load_with_version(Timeline, episode_id)
        except RecordNotFound:
            persisted, timeline_token = None, 0
        timeline_changed = (
            persisted is None
            or persisted.model_dump(mode="json") != cut.model_dump(mode="json")
        )
        if timeline_changed:
            timeline_token = store.save(cut, expected_version=timeline_token)
        approval_is_stale = (
            current_episode.approved_cut_version is not None
            or current_episode.approved_cut_output_id is not None
            or current_episode.approval_review_id is not None
        ) and current_episode.approved_cut_version != timeline_token
        if timeline_changed or approval_is_stale:
            store.save(
                current_episode.model_copy(update={
                    "approved_cut_version": None,
                    "approved_cut_output_id": None,
                    "approval_review_id": None,
                }),
                expected_version=current_episode_token,
            )

    encode_kwargs = {
        "timeline": render_cut,
        "shot_outputs": outputs,
        "profile": profile,
        "output_relative": output_relative,
        "log_relative": log_relative,
        "font_relative": font_relative,
    }
    if audio_asset_bindings:
        encode_kwargs["audio_sources"] = tuple(
            row["path"] for row in audio_asset_bindings
        )
    if any(
        shot_profile.overlay is not None
        and shot_profile.overlay.placement == "on_playback"
        for shot_profile in shot_profiles.values()
    ):
        encode_kwargs["shot_profiles"] = shot_profiles
    if clock_offset_seconds:
        encode_kwargs["clock_offset_seconds"] = clock_offset_seconds
    if card_text_files:
        encode_kwargs["card_text_files"] = card_text_files
        encode_kwargs["narrative_duration_sec"] = cut.total_duration_sec
    result = encoder.run(**encode_kwargs)
    if result.relative_path != output_relative:
        raise JobError(
            JobErrorKind.CORRUPT_ARTIFACT,
            f"timeline encoder wrote {result.relative_path!r}; expected {output_relative!r}",
        )
    if _playback_overlay_font_bindings(
        store, selected_shots, shot_profiles=shot_profiles,
    ) != playback_overlay_fonts:
        raise _invalid("a playback overlay font changed during cut assembly; reassemble the cut")
    if _audio_asset_bindings(store, cut.audio_tracks) != audio_asset_bindings:
        raise _invalid("an episode audio Asset changed during cut assembly; reassemble the cut")
    input_manifest = {
        "schema_version": 3 if audio_asset_bindings else 2,
        "episode_id": episode_id,
        "cut_output_id": output_id,
        "cut_path": result.relative_path,
        "cut_sha256": result.content_sha256,
        "timeline_store_version": timeline_token,
        "timeline_sha256": cut.content_sha256,
        "clock_offset_seconds": clock_offset_seconds,
        "playback_overlay_fonts": playback_overlay_fonts,
        "shot_outputs": [
            _shot_output_binding(shot_id, delivered)
            for shot_id, delivered in sorted(outputs.items())
        ],
    }
    if audio_asset_bindings:
        input_manifest["audio_assets"] = audio_asset_bindings
    input_manifest_relative = cut_input_manifest_path(episode_id, output_id)
    input_manifest_text = (
        json.dumps(input_manifest, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    )
    input_manifest_bytes = input_manifest_text.encode("utf-8")
    receipt_values = {
        "output_id": output_id,
        "episode_id": episode_id,
        "timeline_store_version": timeline_token,
        "timeline_sha256": cut.content_sha256,
        "relative_path": result.relative_path,
        "content_sha256": result.content_sha256,
        "delivery_profile": profile.identity.name,
        "storage_resolution": profile.storage_resolution,
        "output_fps": profile.output_fps,
        "sample_aspect_ratio": profile.sample_aspect_ratio,
        "ffmpeg_identity": normalize_ffmpeg_identity(result.ffmpeg_identity),
        "input_manifest_path": input_manifest_relative,
        "input_manifest_sha256": hashlib.sha256(input_manifest_bytes).hexdigest(),
    }
    if "credit_manifest_path" in EpisodeOutput.model_fields:
        receipt_values["credit_manifest_path"] = credit_manifest_path
        receipt_values["credit_manifest_sha256"] = credit_manifest_sha256
    receipt = EpisodeOutput(**receipt_values)
    with store.command():
        existing = store.list_episode_outputs(episode_id)
        if any(row.output_id == output_id for row in existing):
            raise _invalid(f"cut output id {output_id!r} already has a receipt")
        _write_cut_input_manifest(store, input_manifest_relative, input_manifest_bytes)
        store.append_episode_output(receipt, expected_version=len(existing))
    return receipt


def _outputs_for_timeline(
    store: ProjectStore,
    episode: Episode,
    timeline: Timeline,
) -> dict[str, ShotOutput]:
    episode_shots = set(episode.shot_ids)
    outputs: dict[str, ShotOutput] = {}
    for entry in timeline.entries:
        if entry.type == "shot":
            if not entry.ref:
                raise _invalid("Timeline shot entry is missing its shot reference")
            if entry.ref not in episode_shots:
                raise _invalid(f"Timeline refers to Shot {entry.ref!r}, which is not in the Episode")
            shot = store.load(Shot, entry.ref, episode_id=episode.episode_id)
            _require_assembly_status(shot)
            outputs[shot.shot_id] = _delivered_output(store, shot)
        elif entry.type not in {"card", "pause"}:
            raise _invalid(f"Timeline entry type {entry.type!r} is unsupported")
    if not timeline.entries:
        raise _invalid(f"Timeline for episode {episode.episode_id!r} has no entries")
    return outputs


def _validate_timeline_shape(timeline: Timeline) -> None:
    if not timeline.entries:
        raise _invalid(f"Timeline for episode {timeline.episode_id!r} has no entries")
    cursor = 0.0
    for entry in timeline.entries:
        if not math.isfinite(entry.start_sec) or not math.isfinite(entry.duration_sec):
            raise _invalid("Timeline entry start and duration must be finite numbers")
        if entry.start_sec < cursor:
            raise _invalid("Timeline entries overlap or are out of order")
        if entry.type == "shot" and not entry.ref:
            raise _invalid("Timeline shot entry is missing its shot reference")
        if entry.type == "card":
            if not entry.ref:
                raise _invalid("Timeline card entry must store its text in ref")
            if any(ord(char) < 32 or ord(char) == 127 for char in entry.ref):
                raise _invalid("Narrative Timeline card text must be a single printable line")
        if entry.type == "pause" and entry.ref is not None:
            raise _invalid("Timeline pause entry must not carry a reference")
        if entry.type not in {"shot", "card", "pause"}:
            raise _invalid(f"Timeline entry type {entry.type!r} is unsupported")
        cursor = entry.start_sec + entry.duration_sec


def _delivered_output(store: ProjectStore, shot: Shot) -> ShotOutput:
    from orchestrator.service.compose import degraded_matches_latest_master

    outputs = store.list_shot_outputs(
        shot.shot_id,
        episode_id=shot.episode_id,
        record_version=shot.version,
        kind=ShotOutputKind.DEGRADED,
    )
    if not outputs:
        raise _invalid(
            f"Shot '{shot.shot_id}' has no degraded output; run degrade_media first"
        )
    latest = outputs[-1]
    matches_master, _latest_master = degraded_matches_latest_master(store, shot, latest)
    if not matches_master:
        raise _invalid(
            f"Shot '{shot.shot_id}' degraded output does not match its latest MASTER output; "
            "run degrade_media again"
        )
    return latest


def cut_input_manifest_path(episode_id: str, output_id: str) -> str:
    """Project-relative, immutable path for one cut's bound Shot output receipts."""
    return f"episodes/{episode_id}/outputs/cuts/{output_id}.inputs.json"


def _shot_output_binding(shot_id: str, output: ShotOutput) -> dict[str, object]:
    return {
        "shot_id": shot_id,
        "output_id": output.output_id,
        "record_version": output.record_version,
        "relative_path": output.relative_path,
        "content_sha256": output.content_sha256,
        "postprofile_spec_sha256": output.postprofile_spec_sha256,
    }


def _audio_asset_bindings(
    store: ProjectStore, paths: Sequence[str], *, checkpoint: Callable[[], None] | None = None,
) -> list[dict[str, str]]:
    """Resolve ordered Timeline paths to verified, rights-cleared audio assets."""
    if not paths:
        return []
    registry = store._root.resolve("assets/registry")
    registry_files = sorted(registry.glob("*.json")) if registry.is_dir() else []
    allowed_scopes = {"project", "commercial", "commercial_use", "public"}
    bindings: list[dict[str, str]] = []
    for path in paths:
        if checkpoint is not None:
            checkpoint()
        if not isinstance(path, str) or not path.strip():
            raise _invalid("Timeline.audio_tracks entries must be non-empty registered asset paths")
        matching_ids: list[str] = []
        for registry_file in registry_files:
            if checkpoint is not None:
                checkpoint()
            try:
                raw = json.loads(store._root.read_text(
                    f"assets/registry/{registry_file.name}", encoding="utf-8",
                ))
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                raise _invalid(
                    f"Asset registry record {registry_file.name!r} is unreadable while "
                    f"resolving audio tracks: {exc}", cause=exc,
                ) from exc
            if not isinstance(raw, dict):
                raise _invalid(
                    f"Asset registry record {registry_file.name!r} is not a JSON object"
                )
            if isinstance(raw, dict) and raw.get("file_path") == path:
                matching_ids.append(registry_file.stem)
        matches = [store.load(Asset, asset_id) for asset_id in matching_ids]
        if len(matches) != 1:
            raise _invalid(
                f"Timeline audio path {path!r} resolves to {len(matches)} registered Assets; "
                "each track must resolve to exactly one Asset"
            )
        asset = matches[0]
        normalized_path = asset.file_path.replace("\\", "/").casefold()
        if normalized_path.startswith("references/") or "/references/" in normalized_path:
            raise _invalid(
                f"audio Asset {asset.asset_id!r} points into a private references directory"
            )
        if asset.type not in {"audio", "voice"}:
            raise _invalid(
                f"Timeline audio path {path!r} resolves to Asset {asset.asset_id!r} "
                f"with unsupported type {asset.type!r}"
            )
        if asset.type == "voice" and asset.voice_consent not in {
            "synthetic", "creator_own_voice", "licensed_for_cloning", "licensed_recording",
        }:
            raise _invalid(
                f"voice Asset {asset.asset_id!r} lacks consent to include the recorded voice"
            )
        license_name = _canonical_audio_license(asset.license)
        stable_audio_verified = is_verified_stable_audio_asset(store, asset, checkpoint=checkpoint)
        if license_name == "stability-ai-community-license-output" and not stable_audio_verified:
            raise _invalid(
                f"audio Asset {asset.asset_id!r} claims Stable Audio provenance without a matching "
                "completed Stable Audio GenerationRun receipt and output hash"
            )
        if asset.generated and license_name in {
            "procedural",
            "synthetic",
            "generated speech; rights classification pending creator decision",
        }:
            pass
        elif stable_audio_verified:
            pass
        elif license_name not in {"cc0-1.0", "cc-by-4.0", "cc-by-3.0"}:
            raise _invalid(
                f"audio Asset {asset.asset_id!r} has unsupported or unverified license "
                f"{asset.license!r}"
            )
        if asset.reuse_scope not in allowed_scopes:
            raise _invalid(
                f"audio Asset {asset.asset_id!r} reuse_scope {asset.reuse_scope!r} "
                "does not permit use in this project"
            )
        if not asset.file_path or not asset.checksum:
            raise _invalid(f"audio Asset {asset.asset_id!r} has no registered file hash")
        if Path(asset.file_path).suffix.casefold() != ".wav":
            raise _invalid(
                f"audio Asset {asset.asset_id!r} uses an unsupported format; registered episode "
                "audio tracks must be WAV files"
            )
        try:
            source = store._root.resolve(asset.file_path)
            if not source.is_file():
                raise _invalid(f"audio Asset {asset.asset_id!r} file is missing: {asset.file_path}")
            digest_hash = hashlib.sha256()
            with source.open("rb") as stream:
                header = stream.read(12)
                if len(header) != 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
                    raise _invalid(f"audio Asset {asset.asset_id!r} is not a RIFF/WAVE file")
                digest_hash.update(header)
                while block := stream.read(1024 * 1024):
                    if checkpoint is not None:
                        checkpoint()
                    digest_hash.update(block)
            digest = digest_hash.hexdigest()
        except (ContainmentError, OSError, ValueError) as exc:
            raise _invalid(
                f"audio Asset {asset.asset_id!r} cannot be read inside the project: {exc}",
                cause=exc,
            ) from exc
        if digest != asset.checksum:
            raise _invalid(
                f"audio Asset {asset.asset_id!r} bytes do not match its registered checksum"
            )
        bindings.append({
            "asset_id": asset.asset_id,
            "path": asset.file_path,
            "sha256": asset.checksum,
            "license": asset.license,
            "reuse_scope": asset.reuse_scope,
            "attribution": (asset.attribution or "").strip(),
            "source_url": (asset.source_url or "").strip(),
        })
    return bindings


def _canonical_audio_license(value: str) -> str:
    return canonical_license(value).casefold()


def _include_audio_credits(
    store: ProjectStore,
    credits: dict[str, Any],
    bindings: Sequence[dict[str, str]],
) -> dict[str, Any]:
    """Add timeline audio-track credit entries and blockers consistently with credits.py."""
    existing = {
        row["asset_id"] for row in credits["entries"]
        if isinstance(row, dict) and isinstance(row.get("asset_id"), str)
    }
    entries = list(credits["entries"])
    blockers = list(credits["publication_blockers"])
    plain_text = str(credits["plain_text"])
    if plain_text.strip():
        plain_text = plain_text.rstrip() + "\n\n"
    for binding in bindings:
        asset = store.load(Asset, binding["asset_id"])
        rights = classify_asset_rights(
            asset, verified_stable_audio=is_verified_stable_audio_asset(store, asset),
        )
        if rights.cut_blocker is not None:
            raise _invalid(rights.cut_blocker)
        if asset.asset_id in existing:
            continue
        entries.append(rights.record)
        plain_text += "\n".join(format_asset_credit_lines(rights.record)) + "\n"
        if rights.publication_blocker is not None and rights.publication_blocker not in blockers:
            blockers.append(rights.publication_blocker)
        existing.add(asset.asset_id)
    return {
        **credits,
        "entries": entries,
        "publication_blockers": blockers,
        "plain_text": plain_text.rstrip() + ("\n" if plain_text.strip() else ""),
    }


def _playback_overlay_font_bindings(
    store: ProjectStore,
    shots: Sequence[Shot],
    *,
    shot_profiles: dict[str, PostProfileSpec] | None = None,
) -> list[dict[str, str]]:
    """Bind the bytes used by each on-playback clock to a cut input manifest."""
    from orchestrator.adapters.postprofile.overlay_fit import has_on_playback_overlays

    bindings: list[dict[str, str]] = []
    for shot in sorted(shots, key=lambda item: item.shot_id):
        profile = (shot_profiles or {}).get(shot.shot_id)
        if profile is None:
            profile = derive_postprofile_spec_for_shot(store, shot)[2]
        if not has_on_playback_overlays(profile):
            continue
        overlay = profile.identity.overlay
        font_relative = overlay.font_relative if overlay is not None else None
        if not font_relative:
            raise _invalid(
                f"Shot {shot.shot_id!r} on_playback overlay on PostProfile {profile.identity.name!r} "
                "has no overlay.font_relative path; set overlay.font_relative to "
                "'assets/fonts/overlay.ttf' (installed by create_project / install_default_overlay_font) "
                "or another licensed project-local font"
            )
        try:
            font_path = store._root.resolve(font_relative)
            if not font_path.is_file():
                raise _invalid(
                    f"Shot {shot.shot_id!r} on_playback overlay font is missing: {font_relative}; "
                    "run install_default_overlay_font or set a licensed font_relative"
                )
            font_sha256 = hashlib.sha256(store._root.read_bytes(font_relative)).hexdigest()
        except ContainmentError as exc:
            raise _invalid(
                f"Shot {shot.shot_id!r} on_playback overlay font path is invalid: {exc}",
                cause=exc,
            ) from exc
        except OSError as exc:
            raise _invalid(
                f"Shot {shot.shot_id!r} on_playback overlay font cannot be read: {font_relative}",
                cause=exc,
            ) from exc
        bindings.append({
            "shot_id": shot.shot_id,
            "font_relative": font_relative,
            "font_sha256": font_sha256,
        })
    return bindings


def _write_cut_input_manifest(store: ProjectStore, relative: str, content: bytes) -> None:
    """Persist a new contained manifest without replacing an earlier receipt binding."""
    if store._root.resolve(relative).exists():
        raise _invalid(f"cut input manifest already exists: {relative}")
    store._root.write_bytes(relative, content)


def validate_cut_input_manifest(
    store: ProjectStore,
    cut: EpisodeOutput,
    timeline: Timeline,
    *,
    checkpoint: Callable[[], None] | None = None,
) -> tuple[tuple[Shot, ...], str, str]:
    """Verify a cut's immutable source receipts are still the current Shot outputs."""
    manifest, relative, digest = _read_cut_input_manifest(store, cut)
    rows = manifest["shot_outputs"]
    shot_ids = tuple(sorted({
        entry.ref for entry in timeline.entries if entry.type == "shot" and entry.ref is not None
    }))
    row_ids = tuple(sorted(row.get("shot_id") for row in rows if isinstance(row.get("shot_id"), str)))
    if len(row_ids) != len(rows) or row_ids != shot_ids:
        raise _invalid(
            f"cut {cut.output_id!r} Shot input manifest does not bind its exact Shot set"
        )
    shots: list[Shot] = []
    for row in rows:
        if checkpoint is not None:
            checkpoint()
        shot_id = row["shot_id"]
        try:
            shot = store.load(Shot, shot_id, episode_id=cut.episode_id)
            output = current_degraded_output(store, shot)
        except (RecordNotFound, JobError) as exc:
            raise _invalid(
                f"cut {cut.output_id!r} cannot use Shot {shot_id!r}: {exc}", cause=exc,
            ) from exc
        if row != _shot_output_binding(shot_id, output):
            raise _invalid(
                f"cut {cut.output_id!r} was rendered from a different DEGRADED output for "
                f"Shot {shot_id!r}; reassemble and approve the current cut"
            )
        shots.append(shot)
    playback_overlay_fonts = _playback_overlay_font_bindings(store, shots)
    if manifest["schema_version"] == 1:
        if playback_overlay_fonts:
            raise _invalid(
                f"cut {cut.output_id!r} predates playback overlay dependencies; "
                "reassemble it with assemble_cut"
            )
    elif manifest["schema_version"] == 2:
        if manifest["playback_overlay_fonts"] != playback_overlay_fonts:
            raise _invalid(
                f"cut {cut.output_id!r} playback overlay font dependencies changed; "
                "reassemble and approve the current cut"
            )
    elif manifest["schema_version"] == 3:
        if manifest["playback_overlay_fonts"] != playback_overlay_fonts:
            raise _invalid(
                f"cut {cut.output_id!r} playback overlay font dependencies changed; "
                "reassemble and approve the current cut"
            )
        expected_audio = _audio_asset_bindings(store, timeline.audio_tracks, checkpoint=checkpoint)
        if manifest["audio_assets"] != expected_audio:
            raise _invalid(
                f"cut {cut.output_id!r} audio inputs changed; reassemble and approve the current cut"
            )
    return tuple(shots), relative, digest


def validate_cut_input_manifest_identity(
    store: ProjectStore, cut: EpisodeOutput,
) -> tuple[str, str]:
    """Verify only the immutable sidecar binding to a cut receipt, including history."""
    _manifest, relative, digest = _read_cut_input_manifest(store, cut)
    return relative, digest


def _read_cut_input_manifest(
    store: ProjectStore, cut: EpisodeOutput,
) -> tuple[dict[str, object], str, str]:
    if cut.input_manifest_path is None or cut.input_manifest_sha256 is None:
        raise _invalid(
            f"cut {cut.output_id!r} predates output binding and must be reassembled "
            "with assemble_cut"
        )
    relative = cut.input_manifest_path
    try:
        raw_bytes = store._root.read_bytes(relative)
    except FileNotFoundError:
        raise _invalid(
            f"cut {cut.output_id!r} Shot input manifest is missing: {relative}"
        ) from None
    except OSError as exc:
        raise _invalid(
            f"cut {cut.output_id!r} Shot input manifest cannot be read", cause=exc,
        ) from exc
    digest = hashlib.sha256(raw_bytes).hexdigest()
    if digest != cut.input_manifest_sha256:
        raise _invalid(
            f"cut {cut.output_id!r} Shot input manifest SHA-256 does not match its receipt"
        )
    try:
        manifest = json.loads(raw_bytes.decode("utf-8"))
    except (ValueError, TypeError, UnicodeDecodeError) as exc:
        raise _invalid(
            f"cut {cut.output_id!r} Shot input manifest is not valid JSON", cause=exc,
        ) from exc
    if not isinstance(manifest, dict):
        raise _invalid(f"cut {cut.output_id!r} Shot input manifest must be a JSON object")
    identity = {
        "episode_id": cut.episode_id,
        "cut_output_id": cut.output_id,
        "cut_path": cut.relative_path,
        "cut_sha256": cut.content_sha256,
        "timeline_store_version": cut.timeline_store_version,
        "timeline_sha256": cut.timeline_sha256,
    }
    schema_version = manifest.get("schema_version")
    if type(schema_version) is not int:
        raise _invalid(f"cut {cut.output_id!r} Shot input manifest has an invalid schema_version")
    if schema_version == 1:
        expected_fields = {"schema_version", *identity, "shot_outputs"}
    elif schema_version == 2:
        expected_fields = {
            "schema_version", *identity, "shot_outputs", "clock_offset_seconds",
            "playback_overlay_fonts",
        }
    elif schema_version == 3:
        expected_fields = {
            "schema_version", *identity, "shot_outputs", "clock_offset_seconds",
            "playback_overlay_fonts", "audio_assets",
        }
    else:
        raise _invalid(f"cut {cut.output_id!r} Shot input manifest has an unsupported schema_version")
    if (set(manifest) != expected_fields
            or any(manifest.get(key) != value for key, value in identity.items())):
        raise _invalid(f"cut {cut.output_id!r} Shot input manifest does not match its receipt")
    if schema_version in {2, 3}:
        offset = manifest["clock_offset_seconds"]
        if (type(offset) not in (int, float) or not math.isfinite(offset) or offset < 0):
            raise _invalid(
                f"cut {cut.output_id!r} Shot input manifest has an invalid clock_offset_seconds"
            )
        playback_fonts = manifest["playback_overlay_fonts"]
        if (not isinstance(playback_fonts, list)
                or any(not isinstance(row, dict) for row in playback_fonts)
                or any(
                    set(row) != {"shot_id", "font_relative", "font_sha256"}
                    or not isinstance(row.get("shot_id"), str)
                    or not isinstance(row.get("font_relative"), str)
                    or not isinstance(row.get("font_sha256"), str)
                    or re.fullmatch(r"[0-9a-f]{64}", row["font_sha256"]) is None
                    for row in playback_fonts
                )):
            raise _invalid(
                f"cut {cut.output_id!r} Shot input manifest has invalid playback_overlay_fonts"
            )
    if schema_version == 3:
        audio_assets = manifest["audio_assets"]
        if (not isinstance(audio_assets, list)
                or any(not isinstance(row, dict) for row in audio_assets)
                or any(
                    set(row) != {
                        "asset_id", "path", "sha256", "license", "reuse_scope",
                        "attribution", "source_url",
                    }
                    or not all(isinstance(row.get(key), str) and row[key]
                               for key in ("asset_id", "path", "license", "reuse_scope"))
                    or not all(isinstance(row.get(key), str)
                               for key in ("attribution", "source_url"))
                    or re.fullmatch(r"[0-9a-f]{64}", row.get("sha256", "")) is None
                    for row in audio_assets
                )):
            raise _invalid(f"cut {cut.output_id!r} Shot input manifest has invalid audio_assets")
    rows = manifest["shot_outputs"]
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise _invalid(f"cut {cut.output_id!r} Shot input manifest has invalid shot_outputs")
    return manifest, relative, digest


def _require_assembly_status(shot: Shot) -> None:
    if shot.status in {ShotStatus.REVIEW, ShotStatus.APPROVED}:
        return
    next_steps = {
        ShotStatus.DRAFT: "run build_scene, render_master, and degrade_media",
        ShotStatus.PLANNED: "finish build_scene, render_master, and degrade_media",
        ShotStatus.BLOCKING: "approve framing if required, then run render_master and degrade_media",
        ShotStatus.BUILDING: "finish render_master, then run degrade_media",
        ShotStatus.STALE: "revise the Shot, then run build_scene, render_master, and degrade_media",
        ShotStatus.POST_STALE: "run degrade_media again from the current master, then review the result",
        ShotStatus.REJECTED: "revise the Shot, then run build_scene, render_master, and degrade_media",
        ShotStatus.FAILED: "retry the failed stage, then run degrade_media",
    }
    remediation = next_steps.get(shot.status, "run render_master and degrade_media")
    raise _invalid(
        f"Shot {shot.shot_id!r} is {shot.status.value}; {remediation} to make it eligible "
        "for cut assembly (review or approved with a current degraded output)"
    )


def _ordered_shots(
    store: ProjectStore,
    episode: Episode,
    shot_ids: Sequence[str],
    *,
    script_override: Script | None = None,
) -> tuple[str, ...]:
    """Return the cut-ready Episode shot order after validating Script mappings."""
    scripts = [
        store.load(Script, script_id, episode_id=episode.episode_id)
        for script_id in store.ids(Script, episode_id=episode.episode_id)
    ]
    if script_override is not None:
        scripts = [
            script_override if script.script_id == script_override.script_id else script
            for script in scripts
        ]
        if all(script.script_id != script_override.script_id for script in scripts):
            scripts.append(script_override)
    known = set(shot_ids)
    for script in scripts:
        if not script.beat_to_shot:
            continue
        beat_ids = {beat.beat_id for beat in script.beats}
        unknown_beats = set(script.beat_to_shot) - beat_ids
        if unknown_beats:
            raise _invalid(
                f"Script {script.script_id!r} maps unknown beat(s): {', '.join(sorted(unknown_beats))}"
            )
        mapped = tuple(script.beat_to_shot[beat.beat_id]
                       for beat in script.beats if beat.beat_id in script.beat_to_shot)
        outside = set(mapped) - known
        if outside:
            raise _invalid(
                f"Script {script.script_id!r} maps to Shot(s) outside Episode {episode.episode_id!r}: "
                + ", ".join(sorted(outside))
            )
    return _script_ordered_shot_ids(
        shot_ids, scripts, episode_id=episode.episode_id, strict_ambiguity=True,
    )


def _script_ordered_shot_ids(
    shot_ids: Sequence[str], scripts: Sequence[Script], *, episode_id: str,
    strict_ambiguity: bool = False,
) -> tuple[str, ...]:
    """Order available Shots by mapped Script beats, then retain Episode order.

    This read-only ordering helper tolerates incomplete derivations: mappings to
    Shots that are not in the current Episode are ignored. Cut assembly validates
    those mappings in ``_ordered_shots`` before it calls this helper.
    """
    candidates: list[tuple[Script, tuple[str, ...]]] = []
    known = set(shot_ids)
    for script in scripts:
        if not script.beat_to_shot:
            continue
        mapped = tuple(
            script.beat_to_shot[beat.beat_id]
            for beat in script.beats
            if beat.beat_id in script.beat_to_shot and script.beat_to_shot[beat.beat_id] in known
        )
        if mapped:
            # Keep each episode shot once: a beat can refer back to the same shot.
            unique = tuple(dict.fromkeys(mapped))
            candidates.append((script, unique + tuple(s for s in shot_ids if s not in unique)))
    if not candidates:
        return tuple(shot_ids)

    approved = [row for row in candidates if row[0].approval_review_id is not None]
    chosen = approved if approved else candidates
    orderings = {ordering for _script, ordering in chosen}
    if len(orderings) > 1:
        if not strict_ambiguity:
            return tuple(shot_ids)
        names = ", ".join(sorted(script.script_id for script, _ in chosen))
        raise _invalid(f"Episode {episode_id!r} has ambiguous Script beat ordering: {names}")
    return next(iter(orderings))


def _invalid(message: str, *, cause: BaseException | None = None) -> JobError:
    return JobError(JobErrorKind.INVALID_MANIFEST, message, cause=cause)


def _credit_cards(
    entries: list[dict[str, object]],
    font_path: Path,
    resolution: tuple[int, int],
) -> list[tuple[str, list[str], int]]:
    """Wrap complete attribution blocks using measured delivery-font bounds."""
    width, height = resolution
    if width <= 32 or height <= 32:
        raise _invalid("delivery resolution is too small for a visible credit card")
    fontsize = max(12, min(16, width // 24))
    font = ImageFont.truetype(str(font_path), fontsize)
    max_width = width - 32
    ascent, descent = font.getmetrics()
    line_height = max(ascent + descent, fontsize) + 3
    max_lines = (height - 32) // line_height
    if max_lines < 1:
        raise _invalid("delivery font does not fit vertically inside the credit-card frame")

    def measured_width(value: str) -> int:
        left, _top, right, _bottom = font.getbbox(value)
        return right - left

    def wrap_line(value: str) -> list[str]:
        if not value:
            return [""]
        words = value.split()
        output: list[str] = []
        current = ""
        for word in words:
            chunks: list[str] = []
            piece = ""
            for char in word:
                candidate = piece + char
                if measured_width(candidate) > max_width and piece:
                    chunks.append(piece)
                    piece = char
                else:
                    piece = candidate
            if piece:
                if measured_width(piece) > max_width:
                    raise _invalid("a credit-card glyph is wider than the delivery frame")
                chunks.append(piece)
            for chunk in chunks:
                candidate = f"{current} {chunk}".strip()
                if current and measured_width(candidate) > max_width:
                    output.append(current)
                    current = chunk
                else:
                    current = candidate
        if current:
            output.append(current)
        return output

    cards: list[tuple[str, list[str], int]] = []
    for entry in entries:
        block = [
            str(entry["attribution"]),
            f"Source: {entry['source_url']}",
            f"License: {entry['license']}",
            f"{entry['license_url']}",
        ]
        lines = [wrapped for row in block for wrapped in wrap_line(row)]
        pages = [lines[i:i + max_lines] for i in range(0, len(lines), max_lines)]
        for page in pages:
            cards.append(("\n".join(page), [str(entry["asset_id"])], fontsize))
    return cards
