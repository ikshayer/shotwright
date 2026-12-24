# Spike 31 corpus assessment

Assessment of the saved corpus on 2026-11-27. Read alongside Spike 31's provisional [pair-level findings](../SPIKE_FINDINGS.md#31--viral-horror-study-breakouts-versus-controls) and the [Spike 32 professional-source curriculum](PROFESSIONAL_SOURCES.md), which defines letters A–J. This file records coverage and evidence limits; the ignored viral-study data remain the source for its counts.

## What was analyzed

`selection.json` (`../../_work/viral-study/selection.json`) contains 20 curated pairs (40 videos) across camcorder, liminal, analog, and short-film horror, plus 5 unpaired debuts: 45 selected videos total. The pair IDs, breakout/control roles, groups, channels, and video IDs are recorded there; titles and actual durations are in `discovery.json` (`../../_work/viral-study/discovery/discovery.json`). The selection manifest is the complete stable local index, including videos without successful breakdowns.

There are 63 JSON breakdown artifacts in total: 40 Hydrogen `study` records, 5 Hydrogen `craft-validation` records, and 18 historical validation records across Gemini 3.7/3.8 and Hydrogen v1–v4. Hydrogen `study` has 27 unique selected videos with parsed cinematography arrays (223 notes). The five validation artifacts cover three video IDs. Y3KdMKHKCbI and xoC06C069QM have nonempty craft arrays in both study and validation records, adding two duplicate files and 15 duplicate notes; P6Wpc_nRu7s has no expanded craft array. The corpus therefore has 27 unique selected videos and 223 distinct craft notes; counting those duplicate validation files yields 29 files with nonempty arrays. Do not count copies as extra videos or notes in the study tally.

| Group | Selected | Expanded study records | Selected IDs with expanded notes |
|---|---:|---:|---|
| Camcorder | 8 | 7 | C1 breakout/control; C2 breakout; C3 breakout/control; C4 breakout/control |
| Liminal | 8 | 7 | L1 breakout/control; L2 control; L3 breakout/control; L4 breakout/control |
| Analog | 12 | 5 | A1 breakout/control; A2 breakout; A4 breakout; A5 breakout |
| Short film | 12 | 4 | S2 breakout/control; S3 breakout; S4 breakout |
| Debuts | 5 | 4 | D1, D2, D3, D5 |
| **Total** | **45** | **27** | **27 unique selected videos** |

The 18 selected videos without an expanded study craft record are A2 control B4x-oH4bxU0; A3 breakout/control P6Wpc_nRu7s/PXI56srFtA4; A4 control iT6KnsOLRvg; A5 control SVTImCCtX-Y; A6 breakout/control b5SOr24aBGU/o4Fg4c-9Y_M; C2 control eRfOAMsR-EA; L2 breakout Mv53FYhCaY4; S1 breakout/control 94EdK4-CrXQ/rwkzBitVEJY; S3 control bPUJB6MsZDM; S4 control 0EtvsVjTqWo; S5 breakout/control OX9oy5QXEck/JrKiwFFf-r8; S6 breakout/control CAEwA06omKE/YNTPwdrkXWI; and debut D4 PeLBMdH2zKs. The first two A3 videos have historical/validation records, not expanded study records. Four of five debuts have usable expanded breakdowns. Group and role for every ID are in `selection.json`.

## A–J curriculum coverage

The letters below use the curriculum in [PROFESSIONAL_SOURCES.md](PROFESSIONAL_SOURCES.md). “Direct” means the saved video descriptions contain observable, timestamped examples for that subject; it does not certify the model's descriptions as ground truth. Spike 31 is a sample of horror videos, not a complete filmmaking course.

| Letter and subject | Corpus coverage | What it can support | What remains outside this corpus |
|---|---|---|---|
| A — Directing | Partial | Observable staging, viewpoint, reveals, and actor/operator behavior; e.g. the L1 hallway turn and C1 room composition. | Director intent, performance coaching, and general directing practice. |
| B — Cinematography | Strongest | Timestamped framing, camera movement, lighting, focus/exposure, offscreen-space, and sound-image observations across the eight technique labels. | Lens/photometry instruction and verified physical camera settings. |
| C — Found-footage direction | Direct, narrow | Diegetic camera placement and movement in camcorder, liminal, analog, and surveillance-like examples. | A broad history or production manual; corpus selection is genre-bound. |
| D — Horror | Direct, narrow | Withholding, anomaly/escalation/scare timing, threat visibility, and horror-specific sound/framing examples. | Validated audience response or universal scare rules. |
| E — Scripts/storyboards | Weak | Beat sequences and openings/endings offer story-structure prompts. | Script craft, boards, coverage planning, and screenplay revision methods. |
| F — Lighting/photographic realism | Partial | Visible practicals, darkness, contrast, and exposure changes; useful as image-level references. | Lighting setups, measured exposure, materials/physics, or realism validation. |
| G — Animation/blocking | Partial | Blocking and spatial relationships appear in model observations; production-style labels include animation/3D. | Animation principles, rigging, repeatable blocking exercises, and motion validation. |
| H — Sound | Partial | Sound-image pairing, offscreen cues, ambience, and music cues recur in the notes. | Recording, acoustics, mixing, loudness, and technical sound design. |
| I — Editing/pacing | Partial | Beat timestamps, holds, and rough cut estimates support pilot pacing experiments. | Reliable cut counts, continuity instruction, or audience retention evidence. |
| J — Evaluation | Method evidence only | The corpus has roles, prompt/schema provenance, timestamps, limitations, and pair comparisons; it models cautious evidence handling. | Independent annotation reliability, controlled viewer testing, retention/comment peaks, and causal evaluation. |

## Provenance and validation

Expanded Hydrogen records carry model `gemini-4-hydrogen`, `requested_utc`, video ID, prompt SHA-256 `88359e9ed201869ab60d28d7794599059945988cc2d027e4bdb0268587449b34`, and schema SHA-256 `f74ae257613e02c64177cc707f46a802ab0f9de0b0d4d4a7045a1fa00553b1f4`. The 27 study records span 2026-11-27 06:46:25–11:02:28 UTC. The prompt asks for a full-video viewing, distinguishes observable evidence from inferred effect, and excludes popularity, audience response, and causal speculation. It supplies a public video URL and neutral prompt; breakout/control status and metrics are not given to the model.

The study's actual duration reference is YouTube discovery metadata, not Gemini's runtime estimate. For all 27 expanded study records, their latest beat/craft timestamp is within 0–1 second of or below the metadata runtime, and all have 7–10 notes. This is an overrun check, not independent confirmation of event identity, timing correctness, full viewing, or the scene descriptions. The prompt/schema provides eight craft labels: framing, blocking, camera movement, lighting, focus/exposure, editing, sound-image, and offscreen space. Coverage by label in the 223 notes is: sound-image 128, framing 118, lighting 106, camera movement 98, editing 78, blocking 64, offscreen space 59, focus/exposure 31. Every record touches framing, blocking, lighting, and sound-image; focus/exposure appears in 22/27. Counts overlap because notes can have multiple labels. These technique tags are distinct from the A–J curriculum crosswalk above.

The 27 records have 223 timestamped craft notes, with a grounded `observation`, separate inferred `effect`, and nullable `uncertainty`. Examples show why that separation matters: C1 control's logged first scare at 115 seconds is described as a roar, shake, and whiteout without a clear entity; C4 breakout has visible pursuit at 27 seconds but its logged first scare at 365 seconds; the L1 expanded and historical runs put the first anomaly at 52 and 35 seconds and assign different opening labels. These fields are useful review leads, not objective event labels. Spike 31's [FINDINGS.md](../SPIKE_FINDINGS.md#31--viral-horror-study-breakouts-versus-controls) records these disagreements and gives timestamped video examples.

## Reproducible craft leads and limits

- Framing and spatial disclosure: L1 breakout Y3KdMKHKCbI moves from a symmetrical hallway to a blind turn and courtyard reveal; C1 breakout M1S6S70pOJc holds a room composition with screen, phone, and closet threshold. These are concrete candidate experiments in orientation and layered offscreen space.
- Sound-image cueing: L1 breakout locates a turntable before music and a later figure; C3 breakout d85Yn97lSD0 uses music-box clicks/chimes while the camera is set down. These suggest testable sound-source and restricted-viewpoint beats.
- Camera placement and light: C4 breakout O-1nKkw0mjo uses a fixed monochrome corridor view and later a low rover view; A4 breakout MNJhZmC3Bhk isolates a lit doorway. Such observations can inform blocking, light, and viewpoint tests.
- Pace has no universal cut-rate direction in these records. C1 estimates more cuts per minute for its breakout, while C3 estimates fewer; estimated cut counts are especially uncertain because sampling is about one frame per second.

The matched design is useful for generating within-channel, within-subgenre hypotheses, but successful breakdown coverage is uneven and only 8/20 pairs have both sides with complete craft records according to the current provisional findings. Some pairs have large duration mismatch or questionable comparability (for example L4, and L3's control may be a compilation). The hand-curated selection is not a random sample. The model's shot and cut counts, event labels, and inferred viewer effects are not manual ground truth. No retention, audience-peak/comment analysis, or independent viewer measurements are present. Do not infer why a video went viral, convert these examples into universal rules, or treat model wording as creator intent. Use the notes to design small pilot experiments and evaluate those with the creator and eventual episode data.

## Reproduction

From the repository root, inspect `selection.json`, `discovery/discovery.json`, and `breakdowns/gemini-4-hydrogen/study/*.json` under `_work/viral-study/`. Count unique `video_id` values whose `breakdown.cinematography` is a nonempty array; sum the array lengths only once per study record. Group IDs/roles from the selection manifest, actual durations from discovery metadata. Count each string in each note's `techniques` array (labels are multi-valued). Historical and craft-validation records are useful for repeatability comparison; do not merge them into current study coverage.
