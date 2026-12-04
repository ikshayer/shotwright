"""Phase 2 of spike 31: structured, blind breakdowns of selected videos with the Gemini API.

The model is given only the public YouTube URL and a neutral prompt. It is never told whether a
video is a breakout or a control, nor its view counts, so it cannot rationalise success.
Reads a selected GEMINI_KEY_1..5 from the repository .env and never prints it. One request at a time. Only
HTTP 503 (Google-side overload) is retried, twice; any other error stops the run.

Usage (from the repository root):
  .venv/Scripts/python.exe -B spikes/31_viral_horror_study/analyze.py run --model M --run R VIDEO_ID...
  .venv/Scripts/python.exe -B spikes/31_viral_horror_study/analyze.py compare --model M --runs R1 R2
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from orchestrator.platform.containment import ProjectRoot
OUT = ROOT / "_work" / "viral-study" / "breakdowns"
API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
PAUSE_SECONDS = 45  # spacing between requests to stay inside free-tier token-per-minute limits
OVERLOAD_WAITS = (120, 240)  # bounded retries for HTTP 503 only

PROMPT = """You are a film editor logging a horror video for a craft study. Watch and listen to the
whole video, then fill in the JSON schema. Be literal and specific about what is on screen and in
the soundtrack. Every time is a plain number of seconds from the start of the video: 3 minutes 48
seconds is 228, never 348. Do not speculate about popularity, audience reaction or why the video
might succeed. If something cannot be determined, say so in confidence_notes rather than guessing.

Definitions:
- beat: a continuous stretch with one dramatic function. Types: setup (establishing, normal),
  dread (tension with nothing overt happening), anomaly (something wrong becomes noticeable),
  escalation (the threat or wrongness intensifies), scare (a sudden shock), release (tension drops),
  text_card (on-screen text is the main content), black (black or blank screen), title, credits, other.
- first_anomaly_s: the first moment something wrong is directly shown on screen or heard in the
  soundtrack. A warning, description or premise stated in dialogue, narration or text does not
  count until the wrongness itself is shown or heard.
- first_scare_s: the first sudden shock caused by the threat itself: an entity or threat appearing,
  attacking or being revealed abruptly, usually with a sound sting. Sudden noises from ordinary
  sources (machines powering on, doors, lights) are not scares. null if none.
- scare_count: number of beats of type scare, using the same definition.
- near_silent_share: fraction of runtime with no music and only quiet ambience or silence.
- cut_justifications: how the video explains its cuts inside its own fiction.

Cinematography: provide 6–10 concrete, salient, timestamped decisions in the required
cinematography array. Prioritize choices in 0–15s and 15–30s, held shots and turns, escalation,
and the ending. Include start_s and end_s, one or more technique labels, an observation grounded
in visible/audible evidence, an effect stated separately as an inference about the experience,
and uncertainty (null when confident; otherwise a concise caveat). Techniques: framing, blocking,
camera_movement, lighting, focus_exposure, editing, sound_image, offscreen_space. Be specific
about approximate/unobservable aspects: video sampling limits, ambiguous source, hidden camera
operator, etc. Do not infer focal length or director intent without evidence. If a viewer effect is
uncertain, say so rather than presenting it as fact. Keep observation distinct from effect.
"""

S, N, I, B = {"type": "STRING"}, {"type": "NUMBER"}, {"type": "INTEGER"}, {"type": "BOOLEAN"}


def enum(*values: str) -> dict:
    return {"type": "STRING", "format": "enum", "enum": list(values)}


def nullable(schema: dict) -> dict:
    return {**schema, "nullable": True}


def obj(**props: dict) -> dict:
    return {"type": "OBJECT", "properties": props, "required": list(props)}


def arr(item: dict) -> dict:
    return {"type": "ARRAY", "items": item}


SCHEMA = obj(
    runtime_seconds=N,
    production_style=enum("live_action", "3d_render", "2d_animation", "game_engine", "ai_generated", "mixed"),
    known_ip=nullable(S),
    opening=obj(first_15s=S, first_30s=S,
                hook_type=enum("cold_open_scare", "mystery_question", "recovered_tape_card", "warning_card",
                               "slow_real_time", "title_sequence", "narration", "other")),
    beats=arr(obj(start_s=N, end_s=N,
                  type=enum("setup", "dread", "anomaly", "escalation", "scare", "release", "text_card",
                            "black", "title", "credits", "other"),
                  description=S)),
    first_anomaly_s=nullable(N),
    first_scare_s=nullable(N),
    scare_count=I,
    longest_held_shot_s=N,
    approx_cuts=I,
    near_silent_share=N,
    camera=enum("handheld_camcorder", "static_cctv", "broadcast_tv", "screen_recording", "cinematic",
                "animated", "mixed"),
    cut_justifications=arr(enum("rec_stop", "obstruction", "camera_drop", "broadcast_edit", "signal_loss",
                                "conventional_edit", "none")),
    operator_behaviour=S,
    threat_visibility=enum("never_shown", "glimpses", "partial", "fully_shown"),
    threat_first_clear_view_s=nullable(N),
    narration_mode=enum("voiced", "text_cards", "both", "none"),
    text_cards=arr(obj(start_s=N, end_s=N, words=I)),
    audio=obj(music=B, ambient_bed=B, notable_sound_events=arr(S)),
    ending_type=enum("cut_after_scare", "ambiguous_quiet", "reveal", "death_or_capture", "loop", "cliffhanger",
                     "credits", "other"),
    lore_hooks=arr(S),
    tropes=arr(S),
    cinematography=arr(obj(start_s=N, end_s=N,
                           techniques=arr(enum("framing", "blocking", "camera_movement", "lighting",
                                                "focus_exposure", "editing", "sound_image", "offscreen_space")),
                           observation=S, effect=S, uncertainty=nullable(S))),
    confidence_notes=S,
)
PROMPT_SHA = hashlib.sha256(PROMPT.encode()).hexdigest()
SCHEMA_SHA = hashlib.sha256(json.dumps(SCHEMA, sort_keys=True).encode()).hexdigest()


TIMELINE_TOLERANCE = 1.03
TECHNIQUES = {"framing", "blocking", "camera_movement", "lighting", "focus_exposure",
              "editing", "sound_image", "offscreen_space"}


def actual_durations() -> dict[str, int]:
    """Real video lengths from the phase 1 YouTube metadata."""
    data = json.loads((ROOT / "_work" / "viral-study" / "discovery" / "discovery.json").read_text(encoding="utf-8"))
    out = {}
    for pair in data["breakouts"]:
        for v in (pair["breakout"], pair["control"]):
            if v:
                out[v["id"]] = v["seconds"]
    for v in data["debuts"] + data["seed_uploads"]:
        out[v["id"]] = v["seconds"]
    return out


def validate_cinematography(breakdown: dict | None, actual: int | None) -> list[str]:
    """Return stable, user-readable validation errors for cinematography notes."""
    if not isinstance(breakdown, dict):
        return ["no parsed breakdown"]
    notes = breakdown.get("cinematography")
    if not isinstance(notes, list) or not 6 <= len(notes) <= 10:
        return ["cinematography must contain 6–10 notes"]
    errors: list[str] = []
    for i, note in enumerate(notes):
        if not isinstance(note, dict):
            errors.append(f"cinematography[{i}] must be an object")
            continue
        techniques = note.get("techniques")
        if (not isinstance(techniques, list) or not techniques or
                any(not isinstance(t, str) or t not in TECHNIQUES for t in techniques)):
            errors.append(f"cinematography[{i}] has invalid techniques")
        if not isinstance(note.get("observation"), str) or not note["observation"].strip():
            errors.append(f"cinematography[{i}] needs an observation")
        if not isinstance(note.get("effect"), str) or not note["effect"].strip():
            errors.append(f"cinematography[{i}] needs an effect")
        if "uncertainty" not in note or (note["uncertainty"] is not None and
                                           not isinstance(note["uncertainty"], str)):
            errors.append(f"cinematography[{i}] needs nullable uncertainty")
        start, end = note.get("start_s"), note.get("end_s")
        if (isinstance(start, bool) or not isinstance(start, (int, float)) or not math.isfinite(start) or
                isinstance(end, bool) or not isinstance(end, (int, float)) or not math.isfinite(end) or
                start < 0 or end < start or (actual and end > actual * TIMELINE_TOLERANCE)):
            errors.append(f"cinematography[{i}] has invalid timestamps")
    return errors


def timeline_check(breakdown: dict | None, actual: int | None) -> dict:
    """Flag breakdowns whose timestamps run past the real video (e.g. 3:48 written as 348)."""
    if not isinstance(breakdown, dict) or not actual:
        return {"ok": False, "reason": "duration unknown" if not actual else "no parsed breakdown"}
    try:
        beats = breakdown["beats"]
        if not isinstance(beats, list):
            raise TypeError
        times = [t for beat in beats for t in (beat["start_s"], beat["end_s"])]
    except (KeyError, TypeError):
        return {"ok": False, "actual_s": actual, "reason": "malformed beats"}
    times += [t for t in (breakdown.get("first_anomaly_s"), breakdown.get("first_scare_s"),
                          breakdown.get("threat_first_clear_view_s")) if t is not None]
    notes = breakdown.get("cinematography", [])
    if isinstance(notes, list):
        times += [t for note in notes if isinstance(note, dict)
                  for t in (note.get("start_s"), note.get("end_s"))
                  if isinstance(t, (int, float)) and not isinstance(t, bool)]
    if any(isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) for t in times):
        return {"ok": False, "actual_s": actual, "reason": "malformed timestamps"}
    latest = max(times) if times else 0
    ok = latest <= actual * TIMELINE_TOLERANCE and all(t >= 0 for t in times)
    return {"ok": ok, "actual_s": actual, "latest_time_s": latest,
            **({} if ok else {"reason": "timestamps exceed the video's real length"})}


def load_key(selector: int = 1) -> str:
    if type(selector) is not int or not 1 <= selector <= 5:
        raise SystemExit("--key must select GEMINI_KEY_1 through GEMINI_KEY_5")
    variable = f"GEMINI_KEY_{selector}"
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith(variable + "="):
            value = line.split("=", 1)[1].strip().strip('"').strip("'")
            if not value:
                raise SystemExit(f"{variable} is empty in .env")
            return value
    raise SystemExit(f"{variable} missing from .env")


def analyze(key: str, model: str, video_id: str, *, prompt: str = PROMPT, schema: dict = SCHEMA) -> dict:
    body = {
        "contents": [{"parts": [{"file_data": {"file_uri": f"https://www.youtube.com/watch?v={video_id}"}},
                                {"text": prompt}]}],
        "generationConfig": {"temperature": 0, "responseMimeType": "application/json", "responseSchema": schema},
    }
    req = urllib.request.Request(API.format(model=model), data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "x-goog-api-key": key})
    started = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            data = json.loads(r.read())
    except urllib.error.HTTPError as e:
        text = e.read().decode("utf-8", "replace").replace(key, "<redacted>")
        return {"error": {"http": e.code, "body": text[:1500]}, "seconds": round(time.monotonic() - started, 1)}
    cand = (data.get("candidates") or [{}])[0]
    text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []))
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = None
    return {"breakdown": parsed, "raw_text": None if parsed else text[:4000],
            "finish_reason": cand.get("finishReason"), "usage": data.get("usageMetadata"),
            "model_version": data.get("modelVersion"), "seconds": round(time.monotonic() - started, 1)}


def run(args: argparse.Namespace) -> int:
    key = load_key(args.key)
    durations = actual_durations()
    unknown = [v for v in args.videos if v not in durations]
    if unknown:
        raise SystemExit(f"No real duration for {unknown}; the timeline check needs one")
    root = ProjectRoot(ROOT)
    out_rel = f"_work/viral-study/breakdowns/{args.model}/{args.run}"
    root.make_dir(out_rel)
    failures = 0
    for n, vid in enumerate(args.videos):
        relative = f"{out_rel}/{vid}.json"
        # Resume only a record proven to belong to this exact prompt/schema and already
        # validated. Failed, unparsed, malformed, or stale records always trigger a request.
        try:
            existing = json.loads(root.read_text(relative))
            existing_breakdown = existing.get("breakdown") if isinstance(existing, dict) else None
            if (isinstance(existing, dict) and existing.get("prompt_sha256") == PROMPT_SHA and
                    existing.get("schema_sha256") == SCHEMA_SHA and isinstance(existing_breakdown, dict) and
                    timeline_check(existing_breakdown, durations[vid]).get("ok") and
                    not validate_cinematography(existing_breakdown, durations[vid])):
                print(f"{vid}: reusing verified matching record")
                continue
        except (FileNotFoundError, OSError, UnicodeError, json.JSONDecodeError):
            pass
        if n:
            time.sleep(PAUSE_SECONDS)
        result = analyze(key, args.model, vid)
        # 503 means Google-side overload ("high demand"); retry it a bounded number of times.
        # Every other error is about the request, key or quota and would only repeat.
        for wait in OVERLOAD_WAITS:
            if result.get("error", {}).get("http") != 503:
                break
            print(f"{vid}: 503 overloaded, waiting {wait} s")
            time.sleep(wait)
            result = analyze(key, args.model, vid)
        record = {"video_id": vid, "model": args.model, "run": args.run,
                  "requested_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                  "prompt_sha256": PROMPT_SHA, "schema_sha256": SCHEMA_SHA, **result}
        if "error" not in result:
            record["timeline_check"] = timeline_check(result.get("breakdown"), durations[vid])
            record["cinematography_validation"] = validate_cinematography(result.get("breakdown"), durations[vid])
            record["valid"] = bool(record["timeline_check"].get("ok") and
                                    not record["cinematography_validation"] and
                                    isinstance(result.get("breakdown"), dict))
        path = root.write_text(relative, json.dumps(record, indent=1))
        if "error" in result:
            failures += 1
            print(f"{vid}: HTTP {result['error']['http']} after {result['seconds']} s -> {path.name}")
            if result["error"]["http"] in (400, 403, 404, 429):
                print("stopping: this error would repeat for the remaining videos")
                return 1
        else:
            usage = result.get("usage") or {}
            ok = "ok" if record["valid"] else ("INVALID BREAKDOWN" if result.get("breakdown") else "UNPARSED")
            if not record["valid"]:
                failures += 1
            print(f"{vid}: {ok}, finish {result['finish_reason']}, {result['seconds']} s, "
                  f"prompt tokens {usage.get('promptTokenCount')}, output {usage.get('candidatesTokenCount')}")
    return 1 if failures else 0


def compare(args: argparse.Namespace) -> int:
    a_dir, b_dir = (OUT / args.model / r for r in args.runs)
    rows = []
    for a_path in sorted(a_dir.glob("*.json")):
        b_path = b_dir / a_path.name
        if not b_path.is_file():
            continue
        try:
            a_rec = json.loads(a_path.read_text(encoding="utf-8"))
            b_rec = json.loads(b_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            print(f"{a_path.stem}: malformed record ({type(exc).__name__}); skipped", file=sys.stderr)
            continue
        if not isinstance(a_rec, dict) or not isinstance(b_rec, dict):
            print(f"{a_path.stem}: record root is not an object; skipped", file=sys.stderr)
            continue
        a, b = a_rec.get("breakdown"), b_rec.get("breakdown")
        if not isinstance(a, dict) or not isinstance(b, dict):
            print(f"{a_path.stem}: missing or invalid breakdown; skipped", file=sys.stderr)
            continue
        if (a_rec.get("prompt_sha256") != b_rec.get("prompt_sha256") or
                a_rec.get("schema_sha256") != b_rec.get("schema_sha256") or
                not a_rec.get("prompt_sha256") or not a_rec.get("schema_sha256")):
            raise SystemExit(f"{a_path.stem}: runs used different prompts or schemas; not comparable")
        required_shapes = (("opening", dict), ("beats", list))
        if any(not isinstance(a.get(k), typ) or not isinstance(b.get(k), typ) for k, typ in required_shapes):
            print(f"{a_path.stem}: breakdown is missing required fields; skipped", file=sys.stderr)
            continue

        def gap(field: str):
            x, y = a.get(field), b.get(field)
            return None if x is None or y is None else round(abs(x - y), 1)

        # Match each beat start in run A to the nearest beat start in run B.
        beats_a, beats_b = a.get("beats"), b.get("beats")
        if not isinstance(beats_a, list) or not isinstance(beats_b, list):
            print(f"{a_path.stem}: malformed beat arrays; skipped", file=sys.stderr)
            continue
        try:
            starts_b = [bt["start_s"] for bt in beats_b]
            starts_a = [bt["start_s"] for bt in beats_a]
            if any(isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t)
                   for t in starts_a + starts_b):
                raise TypeError("beat start is not numeric")
        except (KeyError, TypeError):
            print(f"{a_path.stem}: malformed beat timestamps; skipped", file=sys.stderr)
            continue
        beat_gaps = [min(abs(t - s) for s in starts_b) for t in starts_a] if starts_b else []
        enums = ["production_style", "camera", "threat_visibility", "narration_mode", "ending_type"]
        rows.append({
            "video": a_path.stem, "beats": f"{len(a['beats'])}/{len(b['beats'])}",
            "median_beat_start_gap_s": round(statistics.median(beat_gaps), 1) if beat_gaps else None,
            "first_anomaly_gap_s": gap("first_anomaly_s"), "first_scare_gap_s": gap("first_scare_s"),
            "hook": f"{a['opening'].get('hook_type')}/{b['opening'].get('hook_type')}",
            "enum_agreement": f"{sum(a[e] == b[e] for e in enums)}/{len(enums)}",
            "silent_share": f"{a['near_silent_share']}/{b['near_silent_share']}",
            "cuts": f"{a['approx_cuts']}/{b['approx_cuts']}",
        })
    print(json.dumps(rows, indent=1))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--run", required=True)
    r.add_argument("--key", type=int, choices=range(1, 6), default=1,
                   help="select GEMINI_KEY_1 through GEMINI_KEY_5 from .env (no rotation)")
    r.add_argument("videos", nargs="+")
    c = sub.add_parser("compare")
    c.add_argument("--model", required=True)
    c.add_argument("--runs", nargs=2, required=True)
    args = parser.parse_args()
    return run(args) if args.cmd == "run" else compare(args)


if __name__ == "__main__":
    sys.exit(main())
