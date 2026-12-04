"""Phase 1 of spike 31: find recent breakout horror videos and same-channel controls.

YouTube Data API only (no Gemini). Reads YOUTUBE_API from the repository .env and never prints it.
Writes raw data and a reviewable shortlist under _work/viral-study/discovery/ (git-ignored).

Usage (from the repository root):
  .venv/Scripts/python.exe -B spikes/31_viral_horror_study/discover.py [--dry-run]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import statistics
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "_work" / "viral-study" / "discovery"
API = "https://www.googleapis.com/youtube/v3/"

TODAY = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
SETTLED_BEFORE = TODAY - dt.timedelta(days=30)   # views still climbing after this
WINDOW_DAYS = {"camcorder": 365, "short_film": 365,
               # Widened per the design's fallback: too few pairs within 12 months (run 2).
               "liminal": 730, "analog": 730}
WINDOW_START = TODAY - dt.timedelta(days=max(WINDOW_DAYS.values()))

QUERIES = {
    "camcorder": ["found footage horror", "camcorder found footage", "vhs found footage horror"],
    "liminal": ["backrooms found footage", "liminal space horror", "liminal horror found footage",
                "poolrooms found footage"],
    "analog": ["analog horror", "analog horror series", "emergency broadcast analog horror",
               "lost tape analog horror"],
    "short_film": ["horror short film", "short horror film", "scary short film"],
}
SEED_HANDLES = ["@lizardmeninc"]

# Shorts may run to 3:00, so long-form starts at 3:01.
MIN_SECONDS, MAX_SECONDS = 181, 20 * 60
HORROR = re.compile(r"horror|found.?footage|analog|vhs|\btapes?\b|backrooms|liminal|creepy|scary|haunt|"
                    r"ghost|demon|cctv|nightmare|terror|paranormal|monster|entity|cryptid|\blevel \d+", re.I)
# Commentary and promotion about horror rather than horror itself.
NOT_WORK = re.compile(r"\breact|recap|explained|\branks?\b|ranked|ranking|tier list|compilation|\breview|"
                      r"how i (make|made)|tutorial|trailer|teaser|#shorts|behind the scenes|making of|"
                      r"podcast|theor(y|ies)|analysis|reading|narrated|true .*stories|what makes|"
                      r"\bwhy (the|is|do|does|you)\b|characters i can beat|size comparison|recreating|"
                      r"minecraft|roblox|funny moments|gameplay|walkthrough|let'?s play|\b360\b|\bvr\b",
                      re.I)
STOP = {"the", "and", "for", "with", "film", "short", "horror", "official", "found", "footage"}


def title_words(title: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9#]+", title.lower()) if len(w) >= 3 and w not in STOP}
SEED_UPLOAD_PAGES = 4
BREAKOUT_RATIO, BREAKOUT_VIEWS = 5.0, 500_000
CONTROL_MAX_RATIO = 1.0
MIN_PEERS = 8
PEERS = 20
UPLOAD_PAGES = 2            # 100 most recent uploads per channel
QUOTA_CAP = 7_000
COST = {"search": 100}      # every other list call costs 1 unit


class Quota:
    used = 0


def load_key() -> str:
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("YOUTUBE_API="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("YOUTUBE_API missing from .env")


KEY = ""


def call(resource: str, **params) -> dict:
    cost = COST.get(resource, 1)
    if Quota.used + cost > QUOTA_CAP:
        raise SystemExit(f"Quota cap {QUOTA_CAP} would be exceeded at {resource}; stopping")
    Quota.used += cost
    url = API + resource + "?" + urllib.parse.urlencode({**params, "key": KEY})
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace").replace(KEY, "<redacted>")
        raise SystemExit(f"{resource} HTTP {e.code}: {body[:500]}") from None


def seconds(iso: str) -> int:
    m = re.fullmatch(r"P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", iso or "")
    if not m:
        return 0
    d, h, mi, s = (int(x or 0) for x in m.groups())
    return ((d * 24 + h) * 60 + mi) * 60 + s


def when(stamp: str) -> dt.datetime:
    return dt.datetime.fromisoformat(stamp.replace("Z", "+00:00"))


def video_details(ids: list[str]) -> dict[str, dict]:
    out = {}
    for i in range(0, len(ids), 50):
        data = call("videos", part="snippet,statistics,contentDetails,liveStreamingDetails",
                    id=",".join(ids[i:i + 50]), maxResults=50)
        for item in data.get("items", []):
            sn, st = item["snippet"], item.get("statistics", {})
            out[item["id"]] = {
                "id": item["id"], "title": sn["title"], "channel_id": sn["channelId"],
                "channel": sn["channelTitle"], "published": sn["publishedAt"],
                "seconds": seconds(item["contentDetails"].get("duration", "")),
                "views": int(st.get("viewCount", 0)), "likes": int(st.get("likeCount", 0) or 0),
                "comments": int(st.get("commentCount", 0) or 0),
                "live": "liveStreamingDetails" in item or sn.get("liveBroadcastContent") != "none",
                "language": sn.get("defaultAudioLanguage") or sn.get("defaultLanguage") or "",
                "horror_text": " ".join([sn["title"], " ".join(sn.get("tags", [])),
                                         sn.get("description", "")[:500]]),
            }
    return out


def long_form(v: dict) -> bool:
    return MIN_SECONDS <= v["seconds"] <= MAX_SECONDS and not v["live"]


def horror_work(v: dict) -> bool:
    """English (or undeclared) horror piece, not commentary about one."""
    english = not v["language"] or v["language"].lower().startswith("en")
    return english and bool(HORROR.search(v["horror_text"])) and not NOT_WORK.search(v["title"])


def settled(v: dict) -> bool:
    return when(v["published"]) <= SETTLED_BEFORE


def main() -> None:
    global KEY
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="print the planned searches and exit")
    args = parser.parse_args()
    searches = [(g, q, d) for g, qs in QUERIES.items() for q in qs for d in ("short", "medium")]
    if args.dry_run:
        print(f"window {WINDOW_START.date()}..{SETTLED_BEFORE.date()}; {len(searches)} searches "
              f"= {len(searches) * 100} units before channel fetches; cap {QUOTA_CAP}")
        return
    KEY = load_key()
    OUT.mkdir(parents=True, exist_ok=True)

    # Search responses are cached per day: re-running the selection costs no search quota.
    cache = OUT / "raw" / f"search-{TODAY.date()}"
    cache.mkdir(parents=True, exist_ok=True)
    hits: dict[str, set[str]] = {}
    for genre, query, duration in searches:
        days = WINDOW_DAYS[genre]
        suffix = "" if days == 365 else f"-{days}d"
        cached = cache / f"{genre}-{re.sub(r'[^a-z0-9]+', '_', query.lower())}-{duration}{suffix}.json"
        if cached.is_file():
            data = json.loads(cached.read_text(encoding="utf-8"))
        else:
            start = TODAY - dt.timedelta(days=days)
            data = call("search", part="id", q=query, type="video", order="viewCount", maxResults=50,
                        publishedAfter=start.isoformat().replace("+00:00", "Z"),
                        publishedBefore=SETTLED_BEFORE.isoformat().replace("+00:00", "Z"),
                        relevanceLanguage="en", videoDuration=duration)
            cached.write_text(json.dumps(data), encoding="utf-8")
        for item in data.get("items", []):
            hits.setdefault(item["id"]["videoId"], set()).add(genre)
    print(f"searches done: {len(hits)} unique videos, quota {Quota.used}")

    found = video_details(list(hits))
    channel_genres: dict[str, set[str]] = {}
    for vid, v in found.items():
        if v["views"] >= BREAKOUT_VIEWS and long_form(v) and horror_work(v):
            channel_genres.setdefault(v["channel_id"], set()).update(hits[vid])
    for handle in SEED_HANDLES:
        data = call("channels", part="id", forHandle=handle)
        for item in data.get("items", []):
            channel_genres.setdefault(item["id"], set()).add("seed")
    print(f"channels to profile: {len(channel_genres)}, quota {Quota.used}")

    channels: dict[str, dict] = {}
    ids = list(channel_genres)
    for i in range(0, len(ids), 50):
        data = call("channels", part="snippet,statistics,contentDetails", id=",".join(ids[i:i + 50]),
                    maxResults=50)
        for item in data.get("items", []):
            channels[item["id"]] = {
                "id": item["id"], "title": item["snippet"]["title"],
                "subscribers": int(item["statistics"].get("subscriberCount", 0) or 0),
                "uploads": item["contentDetails"]["relatedPlaylists"]["uploads"],
                "genres": sorted(channel_genres[item["id"]]),
            }

    breakouts, debuts, seed_uploads = [], [], []
    for ch in channels.values():
        upload_ids, token = [], None
        is_seed = "seed" in ch["genres"]
        for _ in range(SEED_UPLOAD_PAGES if is_seed else UPLOAD_PAGES):
            params = {"part": "contentDetails", "playlistId": ch["uploads"], "maxResults": 50}
            if token:
                params["pageToken"] = token
            data = call("playlistItems", **params)
            upload_ids += [it["contentDetails"]["videoId"] for it in data.get("items", [])]
            token = data.get("nextPageToken")
            if not token:
                break
        vids = [v for v in video_details(upload_ids).values() if long_form(v) and settled(v)]
        vids.sort(key=lambda v: when(v["published"]))
        ch["profiled_uploads"] = len(vids)
        for v in vids:
            others = sorted((u for u in vids if u["id"] != v["id"]),
                            key=lambda u: abs((when(u["published"]) - when(v["published"])).days))[:PEERS]
            v["peer_count"] = len(others)
            v["peer_median"] = statistics.median(u["views"] for u in others) if others else None
            v["ratio"] = round(v["views"] / v["peer_median"], 2) if v["peer_median"] else None
        if is_seed:
            seed_uploads += [{**v, "channel_title": ch["title"]} for v in vids]
        # A breakout must itself have matched a horror search, so a horror channel's
        # unrelated hit (an ad, a vlog) cannot stand in for it.
        recent = [v for v in vids if v["id"] in hits and horror_work(v)
                  and when(v["published"]) >= TODAY - dt.timedelta(days=max(WINDOW_DAYS[g] for g in hits[v["id"]]))]
        for v in recent:
            if v["views"] < BREAKOUT_VIEWS:
                continue
            if v["peer_count"] < MIN_PEERS:
                debuts.append({**v, "genres": ch["genres"], "subscribers": ch["subscribers"]})
                continue
            if v["ratio"] < BREAKOUT_RATIO:
                continue
            controls = [u for u in vids if u["id"] != v["id"] and u["ratio"] is not None
                        and u["ratio"] <= CONTROL_MAX_RATIO and horror_work(u)
                        and 0.5 <= u["seconds"] / v["seconds"] <= 2.0
                        and abs((when(u["published"]) - when(v["published"])).days) <= 365]
            # Most similar title first (same series or format), then nearest in time.
            words = title_words(v["title"])
            controls.sort(key=lambda u: (-len(words & title_words(u["title"])),
                                         abs((when(u["published"]) - when(v["published"])).days)))
            breakouts.append({"breakout": v, "control": controls[0] if controls else None,
                              "genres": ch["genres"], "subscribers": ch["subscribers"]})

    result = {"generated": TODAY.isoformat(), "window": [WINDOW_START.isoformat(), SETTLED_BEFORE.isoformat()],
              "queries": QUERIES, "seeds": SEED_HANDLES, "quota_used": Quota.used,
              "channels": channels, "breakouts": breakouts, "debuts": debuts, "seed_uploads": seed_uploads}
    (OUT / "discovery.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    write_shortlist(result)
    print(f"breakouts {len(breakouts)} ({sum(1 for b in breakouts if b['control'])} with controls), "
          f"debuts {len(debuts)}, quota used {Quota.used}")


def cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def link(v: dict) -> str:
    return f"[{cell(v['title'])[:70]}](https://www.youtube.com/watch?v={v['id']})"


def write_shortlist(result: dict) -> None:
    lines = [f"# Spike 31 discovery shortlist ({result['generated'][:10]})", "",
             f"Window {result['window'][0][:10]} to {result['window'][1][:10]}. Ratio = views / median of "
             f"the channel's {PEERS} nearest long-form uploads. One breakout per channel per group, "
             f"best ratio first. Group = the search queries that found the channel. Quota used: "
             f"{result['quota_used']}.", ""]
    groups = ["camcorder", "liminal", "analog", "short_film"]
    for g in groups:
        rows = [b for b in result["breakouts"] if g in b["genres"]]
        best: dict[str, dict] = {}
        for b in sorted(rows, key=lambda b: -b["breakout"]["ratio"]):
            best.setdefault(b["breakout"]["channel_id"], b)
        lines += [f"## {g} ({len(best)} channels, {WINDOW_DAYS[g]}-day window)", "",
                  "| Breakout | Channel | Published | Length | Views | Ratio | Control | Control views | Control ratio |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for b in list(best.values())[:12]:
            v, c = b["breakout"], b["control"]
            ctrl = (link(c), f"{c['views']:,}", f"{c['ratio']}") if c else ("none found", "", "")
            lines.append(f"| {link(v)} | {cell(v['channel'])} | {v['published'][:10]} | "
                         f"{v['seconds'] // 60}:{v['seconds'] % 60:02d} | {v['views']:,} | {v['ratio']} | "
                         f"{ctrl[0]} | {ctrl[1]} | {ctrl[2]} |")
        lines.append("")
    lines += ["## Seed channels: every long-form upload, any date, best ratio first", "",
              "| Video | Channel | Published | Length | Views | Ratio |", "|---|---|---|---|---|---|"]
    for v in sorted(result["seed_uploads"], key=lambda v: -(v["ratio"] or 0)):
        lines.append(f"| {link(v)} | {cell(v['channel_title'])} | {v['published'][:10]} | "
                     f"{v['seconds'] // 60}:{v['seconds'] % 60:02d} | {v['views']:,} | {v['ratio']} |")
    lines.append("")
    lines += ["## Debut breakouts (too few uploads for a stable ratio, not paired)", "",
              "| Video | Channel | Published | Views | Uploads profiled | Groups |", "|---|---|---|---|---|---|"]
    for v in sorted(result["debuts"], key=lambda v: -v["views"])[:20]:
        lines.append(f"| {link(v)} | {cell(v['channel'])} | {v['published'][:10]} | {v['views']:,} | "
                     f"{v['peer_count'] + 1} | {', '.join(v['genres'])} |")
    (OUT / "SHORTLIST.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
