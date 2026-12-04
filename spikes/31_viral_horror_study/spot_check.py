"""Render breakdowns as a readable sheet for the creator to check against the actual videos.

Usage: .venv/Scripts/python.exe -B spikes/31_viral_horror_study/spot_check.py MODEL RUN VIDEO_ID...
Writes _work/viral-study/SPOT_CHECK.md (git-ignored).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from orchestrator.platform.containment import ProjectRoot

BASE = ROOT / "_work" / "viral-study" / "breakdowns"


def clock(seconds) -> str:
    if seconds is None:
        return "none"
    s = int(round(seconds))
    return f"{s // 60}:{s % 60:02d}"


def markdown_cell(value) -> str:
    """Keep arbitrary cell text on one row and escape Markdown table delimiters."""
    if value is None or value == "":
        value = "—"
    return str(value).replace("\r\n", " ").replace("\r", " ").replace("\n", " ").replace("|", "\\|")


def time_link(url: str, start: float, end: float) -> str:
    return f"[{clock(start)}–{clock(end)}]({url}&t={int(start)}s)"


def main() -> None:
    parser = argparse.ArgumentParser(description="Render breakdowns as a creator spot-check sheet.")
    parser.add_argument("model")
    parser.add_argument("run")
    parser.add_argument("videos", nargs="+")
    parser.add_argument("--output", help="project-relative markdown path (default: _work/viral-study/SPOT_CHECK.md)")
    args = parser.parse_args()
    model, run, videos = args.model, args.run, args.videos
    lines = ["# Spike 31 spot-check", "",
             "Watch each video and mark anything wrong: a beat at the wrong time, something described that "
                  "does not happen, or an important moment missing. Times are minutes:seconds. "
                  "Separate what you directly observe from your interpretation of its effect.", ""]
    for vid in videos:
        rec = json.loads((BASE / model / run / f"{vid}.json").read_text(encoding="utf-8"))
        b = rec["breakdown"]
        url = f"https://www.youtube.com/watch?v={vid}"
        lines += [f"## [{vid}]({url})", "",
                  f"- Style: {b['production_style']}, camera {b['camera']}, narration {b['narration_mode']}, "
                  f"threat {b['threat_visibility']}, ending {b['ending_type']}",
                  f"- First anomaly {clock(b['first_anomaly_s'])}, first scare {clock(b['first_scare_s'])}, "
                  f"{b['scare_count']} scares, about {b['approx_cuts']} cuts, "
                  f"{round(b['near_silent_share'] * 100)}% near-silent",
                  f"- Opening ({b['opening']['hook_type']}), first 15s · {b['opening']['first_15s']}",
                  f"- Opening, first 30s · {b['opening'].get('first_30s', '—')}"]
        cinematography = b.get("cinematography", [])
        if cinematography:
            lines += ["", "### Cinematography spot-check", "",
                      "Check Gemini's visible and audible observations against playback. The effect column "
                      "records a possible viewer experience. Mark corrections in the final column.", "",
                      "| Time | Technique | Observed | Inferred effect | Uncertainty | Spot-check / correction |",
                      "|---|---|---|---|---|---|"]
            for item in cinematography:
                time_range = time_link(url, item['start_s'], item['end_s'])
                technique = ", ".join(item['techniques']).replace('_', ' ')
                cells = (time_range, technique, item['observation'], item['effect'], item['uncertainty'])
                lines.append("| " + " | ".join(map(markdown_cell, cells)) + " | |")
        if b.get("confidence_notes"):
            lines += ["", f"Model confidence notes · {b['confidence_notes']}"]
        lines += ["", "### Story beats", "", "| Time | Type | What happens | Correct? |", "|---|---|---|---|"]
        for beat in b["beats"]:
            time_range = time_link(url, beat['start_s'], beat['end_s'])
            lines.append(f"| {time_range} | {beat['type']} | {markdown_cell(beat['description'])} | |")
        lines += ["", f"Tropes · {', '.join(b['tropes'])}", ""]
    out = args.output or "_work/viral-study/SPOT_CHECK.md"
    ProjectRoot(ROOT).write_text(out, "\n".join(lines) + "\n")
    print(out)


if __name__ == "__main__":
    main()
