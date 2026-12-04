# Spike 31: what separates breakout horror videos from their channel's ordinary uploads

**Status:** design agreed 2026-11-26. Phase 1 used YouTube-only discovery; its shortlist was
submitted to the creator before the corpus was sent to Gemini.

**Phase 1 result (2026-11-27):** three discovery runs (7,782 YouTube units in total). Run 1 let any
breakout on a horror channel count and was dominated by ads, games and Shorts. Runs 2 and 3 require
the breakout itself to match a horror search, require 3:01 or longer, exclude commentary, games and
VR by title, pick controls by title similarity, and widen liminal and analog to 24 months. 20
pairs plus 5 unpaired debuts were then curated by hand into `_work/viral-study/selection.json`.

**Validation result (2026-11-27):** `gemini-3.8-flash` is unusable: in 5 of 7 breakdowns it wrote
minutes:seconds as digits (3:48 as 348), and two runs repeated the same corruption, so the
run-to-run comparison alone did not catch it. (`gemini-3.7-flash` requests were served by 3.8.)
`gemini-4-hydrogen` matched the real length in all 9 of its breakdowns, and is the study model.
`analyze.py` now rejects any breakdown whose timestamps run past the video's real length; this
catches overruns only, not a wrong time that still falls inside the video. After tightening the
scare and anomaly definitions, two Hydrogen runs agreed on beat boundaries (median gap 0 s) and
first scare (1 s); first anomaly differed by 48 s on a genuinely ambiguous moment, so it is
reported as a soft measure. Free-tier Hydrogen allows 20 requests per day per project, retries
and failures included, so 45 videos take three days unpaid.

**Current status (2026-11-27).** The creator approved continuing with Gemini and declined a manual
spot-check. The historical v3 results cover beats and timing only. The expanded prompt and schema
require fresh breakdowns for cinematography analysis; those observations remain model-assisted.
Use numeric integrity checks and internal evidence review to catch timestamp and unsupported-claim
problems. Do not infer audience causality or treat possible viewer effects as measured audience
response.

**Cinematography priority (creator, 2026-11-27):** capture 6–10 concrete, salient decisions per
video with start and end timestamps. Prioritize the opening 0–15 and 15–30 seconds, held shots and
turns, escalation, and the ending. Record observable craft evidence separately from a possible
viewer effect, and state uncertainty where that effect or evidence is unclear. Cover relevant
choices in framing, blocking, camera movement, lighting, focus/exposure, editing/cuts, sound-image
relationships, and offscreen space. Keep focal length and director intent out unless the evidence
supports them; call out approximate timing and what cannot be observed from sampled video.

**Creator decisions (2026-11-26):** all four subgenres; seed channel `@lizardmeninc`; focus on
recent breakouts. The window is set to videos published in the last 12 months that are at least
30 days old, widening to 24 months only for a subgenre with fewer than its target pairs (recorded
when used). Target pairs: camcorder 4, liminal 4, analog 6, short film 6.

**Discovery method:** `search.list` (100 units each) ordered by view count within the window, a
few queries per subgenre, English-relevance, short and medium durations. Each candidate channel's
recent uploads are then fetched (1 unit per 50) to compute success ratios. Shorts (60 s or less)
and live streams are excluded. Channels with fewer than 8 other long-form uploads cannot give a
stable ratio and are reported separately as debut breakouts rather than paired.

## Why

The elevator pilot read as rushed because no script, runtime or pacing target existed. The only
agent guidance is `scene_realism.md` (materials and geometry). This study produces evidence for a
pacing and structure guide and for the pilot script. It informs craft decisions; it is not a
formula for virality and it never copies a specific work.

## Questions to answer

1. **Openings.** What happens in the first 15 and 30 seconds of breakouts compared with controls?
   Cold open, recovered-tape card, slow real-time start? This settles the tension between dread
   pacing and YouTube retention.
2. **Pacing.** Time to first anomaly, spacing between escalations, length of held shots, and the
   share of runtime that is near-silent.
3. **Camera grammar.** How cuts are justified (REC stop, obstruction, fall, broadcast edit), and
   how operator fear shows in the camera.
4. **Withholding.** How much of the threat is shown, and for how long.
5. **Text and narration.** Voiced, text cards, both or neither; card reading time.
6. **Endings and lore.** Ending type, and details planted for viewers to decode.
7. **Packaging.** Title and thumbnail patterns, kept separate from the film itself.
8. **Saturation.** Which tropes recur so often that our episodes should avoid or subvert them,
   in particular those near our premise (liminal spaces, camcorder, wrong-but-familiar home).

## Selection: matched pairs, not a list of hits

Studying only viral videos teaches what horror videos have in common, not what made them spread.

- **Success measure:** a video's views divided by the median views of the same channel's
  surrounding 20 uploads. This removes channel size.
- **Pairs:** for each breakout (ratio at least 5, at least 500k views), pick a control from the
  **same channel**, similar subgenre and length, with ratio at most 1.
- **Size:** 20 pairs (40 videos), 1 to 20 minutes long, published within the last five years.
- **Scope:** camcorder found footage, analog horror (tapes, broadcasts), liminal and
  wrong-place horror, and short YouTube horror films.
- **Seeding:** channels chosen by the creator plus a reviewed seed list. Avoid `search.list`
  (100 quota units each); channel uploads and statistics cost 1 unit per call.

## Per-video breakdown

One JSON record per video, produced with a fixed prompt and an enforced JSON schema, recording
model ID, prompt hash and request time.

- **Identity and metrics:** video and channel IDs, publish date, runtime, views, likes, comment
  count, channel median, success ratio.
- **Packaging:** title, title pattern, thumbnail description.
- **Opening:** what happens in the first 15 s and 30 s; hook type.
- **Beats:** ordered list of start time, end time, type (setup, dread, anomaly, escalation, scare,
  release, text card, black) and a one-line description.
- **Derived timings:** first anomaly, first scare, number of escalations, longest held shot,
  approximate cuts per minute, near-silent share.
- **Grammar:** camera type (handheld, static, CCTV, broadcast), cut justifications, narration
  mode, ending type, lore hooks, tropes.
- **Audience peaks:** the top 500 comments by relevance (5 units), with every `m:ss` mention
  extracted and binned into a histogram. These are moments viewers marked themselves.

Gemini samples about 1 frame per second, so cut counts and single-frame tricks are approximate.
Beat timings at about one second are fine.

## Validation before trusting the corpus

- **Model choice:** run 3 videos on two candidate models (a 3.x Flash with the newer agentic video
  mode, and one larger model if free quota allows). Keep the more consistent one for the whole
  study.
- **Repeatability:** run the same 3 videos twice; beat timings should agree within about 2 s.
- **Evidence review:** check each breakdown against the recorded runtime and inspect its scene
  descriptions for support for the claimed craft effects. Treat the resulting notes as model
  observations and flag disagreements between runs.

## Analysis

Compare breakouts with their paired controls feature by feature. With 20 pairs only large effects
show, so findings are hypotheses for our own episodes to test, not laws. Each rule in the eventual
guide cites the videos that support it. Retention data from our own published episodes is the
eventual ground truth.

## Outputs

- `_work/viral-study/` (git-ignored): raw API responses, comment text, per-video JSON.
- `spikes/31_viral_horror_study/FINDINGS.md`: answers to the questions above with evidence.
- Then a short horror pacing and camera guide next to `scene_realism.md`, served by the
  Shotwright MCP, plus changes to the pilot script.

## Rules

- Public videos by URL only. Nothing is downloaded.
- The creator selected `GEMINI_KEY_2` through `GEMINI_KEY_5` for the new analysis. Each invocation
  uses one key from `.env`. A 429 stops the run. The YouTube key is `YOUTUBE_API`. The runner
  keeps credentials out of logs and study records.
- No unreleased Shotwright scripts, footage or plans are sent to the free tier.
- Raw YouTube API data and comment text stay out of git. Check the YouTube API data-retention
  policy before keeping them beyond the study.
- Extract principles; never reproduce a specific work's story, characters, look or sound.

## Budget

- **Gemini:** about 40 videos at about 10 minutes is about 7 hours of video, within one day's
  free 8 hours. Validation runs add about 1 hour; spread over two days.
- **YouTube:** about 20 channels, with uploads lists, statistics and comments, is well under
  1,000 of the 10,000 daily units.

## Decisions needed from the creator

1. Seed channels or specific videos you consider breakouts, if any.
2. Confirm the scope above, or narrow it to camcorder found footage only.
3. Who runs it: Claude Code in this repo, or Antigravity from this document.
