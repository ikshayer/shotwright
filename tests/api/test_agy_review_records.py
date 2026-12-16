"""Persistence and projection compatibility for agy review records."""

from __future__ import annotations

import hashlib

from orchestrator.domain.entities import Project
from orchestrator.platform.containment import ProjectRoot
from orchestrator.service.audio_review import (
    get_audio_review,
    list_audio_reviews,
    persist_audio_review_report,
)
from orchestrator.store.json_store import ProjectStore


def test_agy_record_is_readable_through_get_and_list_projections(tmp_path) -> None:
    project_path = tmp_path / "p1"
    project_path.mkdir()
    project_root = ProjectRoot(project_path)
    store = ProjectStore(project_root)
    store.save(Project(project_id="p1", title="Agy projection", output_profile="dvr-2005"), expected_version=0)
    audio_review_id = "agy-projection"
    brief = "Preserve the quiet motor bed."
    snapshot = {
        "backend": "agy", "requested_backend": "auto",
        "backend_selection_reason": "agy_review was ready at submission.",
        "target": {"kind": "asset", "asset_id": "asset1", "sha256": "a" * 64, "demuxer": "wav"},
        "brief": brief, "brief_sha256": hashlib.sha256(brief.encode("utf-8")).hexdigest(),
        "brief_actor": "agent", "mode": "audio", "start_sec": 10.0, "duration_sec": 2.0,
        "expected_events": [{"label": "motor", "start_sec": 10.25}],
    }
    helper_report = {
        "backend": "agy", "status": "completed",
        "input_coverage": {
            "requested_interval": [10.0, 12.0],
            "completed_intervals": [[10.0, 12.0]],
            "uncovered_intervals": [],
        },
        "windows": [], "batches": [], "has_truncated_responses": False,
        "errors": [], "limitations": [], "advisory": True,
        "sound_events": [{
            "start_s": 10.25, "end_s": 10.5, "description": "a quiet motor",
            "relative_loudness": "quiet",
        }],
        "artificial_sounds": [], "overall_summary": "A quiet motor bed.",
        "comparison": {
            "matched": [{
                "expected_label": "motor", "agy_description": "a quiet motor",
                "expected_start_sec": 10.25, "heard_start_sec": 10.25,
            }],
            "heard_not_expected": [], "expected_not_heard": [],
            "possible_invented_voice": [],
        },
        "comparison_reason": None,
        "agy_provenance": {
            "executable_path": "C:/test/agy.exe", "model": "gemini-4-hydrogen-high",
            "exit_code": 0, "duration_seconds": 5.0,
            "prompt_template_version": "test-v1", "prompt_template_sha256": "c" * 64,
            "prompt_sha256": "d" * 64, "staged_audio_sha256": "e" * 64,
            "frames": [], "raw_stdout": "{}", "raw_stderr": "",
        },
    }

    persist_audio_review_report(
        store, audio_review_id=audio_review_id, job_id="job-agy-projection",
        snapshot=snapshot, helper_report=helper_report,
    )

    projected = get_audio_review(store, audio_review_id)
    assert projected["audio_review_id"] == audio_review_id
    assert projected["backend"] == "agy"
    assert projected["backend_selection_reason"] == "agy_review was ready at submission."
    assert projected["sound_events"][0]["description"] == "a quiet motor"
    assert projected["comparison"]["matched"][0]["expected_label"] == "motor"
    assert "measurement" in projected["comparison_guidance"].lower()
    assert projected["policy"]
    assert projected["reliability"]["sound_events"] == {"timing": "high", "identity": "verify"}
    assert projected["agy_provenance"]["prompt_sha256"] == "d" * 64

    entries = list_audio_reviews(store)
    assert len(entries) == 1
    assert entries[0]["audio_review_id"] == audio_review_id
    assert entries[0]["backend"] == "agy"
    assert entries[0]["status"] == "completed"
    assert entries[0]["target"]["asset_id"] == "asset1"