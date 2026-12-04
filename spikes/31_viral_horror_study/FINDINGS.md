# Spike 31 findings (provisional)

**Provisional.** Gemini returned usable breakdowns for **27 of 45 selected videos**, with
**223 timestamped craft notes**, **8 complete matched pairs out of 20** (C1, C3, C4, L1, L3, L4,
A1, and S2), and **4 usable unpaired debuts out of 5**. C2 and L2 remain unresolved after 503
overloads. C4 and L4 completed on retry. The run ended with 12 saved 503s, 3 daily quota stops,
and 3 unattempted videos.

Gemini recorded a limit of 20 requests per project per model per day in each 429 response. On
November 27, the analog cohort paused at b5SOr24aBGU at 09:02 UTC, short films at JrKiwFFf-r8 at
10:07 UTC, and debuts at PeLBMdH2zKs at 11:08 UTC. The unattempted videos are o4Fg4c-9Y_M,
CAEwA06omKE, and YNTPwdrkXWI.

Gemini supplied the observations. The study checks timestamp bounds against recorded runtimes
and looks for consistency across model descriptions. Viewer effects remain craft hypotheses.
The study has no audience retention measurements.

## Provisional lead synthesis

Across eight complete pairs, Gemini logs an earlier first anomaly in six breakouts. It logs the
first scare later in five breakouts, earlier in one, and absent in two. These timings use elapsed
seconds. In S2, the breakout's first scare is later by seconds (163 versus 154) and earlier as a
share of runtime (58% versus 62%). Estimated cuts per minute are higher in five breakouts and
lower in three. An early irregularity followed by a delayed threat reveal is a candidate to test
in the pilot. [Cross-pair timing](#cross-pair-timing-caveat) and
[first-scare examples](#first-scare-timing-across-eight-pairs).

## L1 liminal pair

The pair is Liminal Files: breakout **Y3KdMKHKCbI** (238 s actual metadata) and control
**xoC06C069QM** (235 s actual metadata). The fresh records report runtime 237/234 s and pass their
saved timeline checks through 237/238 and 234/235 s, respectively. Both records have `valid: true`
and the same expanded prompt/schema hashes: breakout record (`../../_work/viral-study/breakdowns/gemini-4-hydrogen/craft-validation/Y3KdMKHKCbI.json`),
control record (`../../_work/viral-study/breakdowns/gemini-4-hydrogen/craft-validation/xoC06C069QM.json`).
Actual durations and pair identity are from the saved discovery metadata (`../../_work/viral-study/discovery/discovery.json`)
and curated selection (`../../_work/viral-study/selection.json`).

- **Geography and viewpoint.** Gemini describes a steady, symmetrical hallway in the breakout,
  then a blind turn at 0:25 and a pan across a large indoor courtyard at 0:51. It describes the
  control moving slowly through uniform yellow partitions from 0:12 before turning into a dimmer
  corridor around 1:51. A held passage can build anticipation by establishing the layout and
  giving the viewer successive discoveries as the viewpoint changes.
  [Breakout turn](https://www.youtube.com/watch?v=Y3KdMKHKCbI&t=25s),
  [breakout courtyard](https://www.youtube.com/watch?v=Y3KdMKHKCbI&t=51s),
  [control opening](https://www.youtube.com/watch?v=xoC06C069QM&t=12s).
- **Sound tied to place.** The breakout locates an unattended turntable before the roar and
  balcony encounter. The control keeps fluorescent hum and footsteps prominent before distant
  vocalizations during the approach. A sound source the operator can inspect gives the camera a
  reason to turn before the threat appears.
  [Breakout turntable](https://www.youtube.com/watch?v=Y3KdMKHKCbI&t=157s),
  [control approach](https://www.youtube.com/watch?v=xoC06C069QM&t=143s).
- **Escalation and ending.** Gemini places the breakout's figure above the camera and describes a
  whip down into a sprint before near-dark hiding. The control reportedly moves from a distant
  silhouette to a closer reveal by a pillar, then from darkness to a bright office. These are
  distinct ways to vary threat distance, interrupt spatial orientation, and end a chase.
  [Breakout chase](https://www.youtube.com/watch?v=Y3KdMKHKCbI&t=205s),
  [control chase](https://www.youtube.com/watch?v=xoC06C069QM&t=167s),
  [control office](https://www.youtube.com/watch?v=xoC06C069QM&t=196s).

## Repeatability caveat

The historical Hydrogen v3 breakdown for Y3KdMKHKCbI used the prior prompt/schema and is useful
only as a historical observation. It logged first anomaly at 00:35 and `recovered_tape_card`; the
expanded record logs 00:52 and `slow_real_time`. Both retain first scare at 03:26, while held-shot
estimate shifts 89 to 90 s, near-silent share 0.68 to 0.65, and cut estimate remains 12. The saved
actual duration is 238 s. Even within the expanded record, a corridor note at 2:00–2:15 overlaps
beats describing the courtyard lobby. Use the approximate intervals for review and treat the opening
and anomaly labels as uncertain. Historical v3 record (`../../_work/viral-study/breakdowns/gemini-4-hydrogen/v3/Y3KdMKHKCbI.json`).

## C3 camcorder pair

The expanded study records are valid; the breakout **d85Yn97lSD0** passes its timeline check at
408 s against 409 s actual metadata, and the control **moMVFruX764** passes at 482/482 s. See the
breakout record (`../../_work/viral-study/breakdowns/gemini-4-hydrogen/study/d85Yn97lSD0.json`) and
control record (`../../_work/viral-study/breakdowns/gemini-4-hydrogen/study/moMVFruX764.json`).

- **Opening:** [00:26](https://www.youtube.com/watch?v=d85Yn97lSD0&t=26s) the breakout's logged
  startle comes after a flashlight-lit approach and a voice sighing about returning to the site;
  stage spotlights then flare with fanfare/cheering and the handheld camera whips toward them.
  In the control, a flashlight sweeps a dark exit hall before [00:11](https://www.youtube.com/watch?v=moMVFruX764&t=11s)
  reveals Springtrap under an isolated overhead light with a screech sting. This pair contrasts a
  gradual, operator-led approach and abrupt environmental change with a cold scare.
- [02:31](https://www.youtube.com/watch?v=d85Yn97lSD0&t=151s): the operator sets the camcorder on
  a counter facing the dining tables. The frame stays static while metallic winding clicks and
  music-box chimes occur offscreen. The record suggests this framing removes the operator's ability
  to scan while leaving sounds outside the frame.
- **Viewpoint shifts:** that set-down gives a static, operator-bound view; the control uses a
  hiding gap as an inner frame at [00:48](https://www.youtube.com/watch?v=moMVFruX764&t=48s), then
  switches from mobile POV to fixed CCTV feeds at [03:03](https://www.youtube.com/watch?v=moMVFruX764&t=183s).
  These are distinct ways to limit or relocate the viewpoint during suspense.
- [03:25](https://www.youtube.com/watch?v=d85Yn97lSD0&t=205s): during the office encounter, the
  view drops behind the Freddy mask eyeholes as loud buzzing continues, limiting the visible field.
- **Light and cutting:** the control moves from a flashlight-lit dark approach to [05:26](https://www.youtube.com/watch?v=moMVFruX764&t=326s)
  whiteout at an open exit. Gemini estimates about 12 cuts across the breakout's 409 s and 47
  across the control's 482 s (roughly 1.8 vs 5.9 per minute); these counts are approximate and
  may include static/glitch transitions.

The historical v3 record logs first scare at 173 s, identifying a close Toy Chica encounter; the
expanded study logs 197 s, identifying Toy Bonnie at the vent with Toy Freddy in the hall before
the mask sequence. This is a disagreement about event identification and the scare definition,
not a settled correction. V3 record (`../../_work/viral-study/breakdowns/gemini-4-hydrogen/v3/d85Yn97lSD0.json`).
These observations support possible framing and sound-image pilot experiments; they establish
neither creator intent, production gear, nor why the video spread.

## C1 camcorder pair and wrong-home pilot relevance

Both saved C1 records are valid. The breakout M1S6S70pOJc passes at 496/497 s; the control
uO8ngUpyzXk passes at 314/314 s.

- **Opening.** The breakout starts with daylight ambience and a readable home exterior; an anomalous
  object is logged at 35 s. The control starts with a flashlight view outdoors and a brief,
  unexplained silhouette at 6 s. Its `first_scare_s` is logged at 115 s, though the corresponding
  craft note describes a roar, camera shake, and whiteout without a clearly visible entity. Treat
  that timestamp as an uncertain sound-led event label. [Breakout opening](https://www.youtube.com/watch?v=M1S6S70pOJc&t=15s),
  [control opening](https://www.youtube.com/watch?v=uO8ngUpyzXk&t=6s),
  [control event](https://www.youtube.com/watch?v=uO8ngUpyzXk&t=115s).
- **Wrong-home pilot experiment.** Test an oriented daytime exterior before the first anomaly and
  a separate opening with a restricted flashlight field. Later, the breakout isolates a dark
  closet threshold around 155 s and sustains a room composition layering screen, phone, and that
  threshold from 274-350 s. The control's exploration uses a narrow flashlight field, then checks
  an empty outbuilding, circles, and returns around 243 s. These observations describe framing
  options; the records cannot establish the original creators' reasons. [Breakout threshold](https://www.youtube.com/watch?v=M1S6S70pOJc&t=155s),
  [breakout room](https://www.youtube.com/watch?v=M1S6S70pOJc&t=274s),
  [control search](https://www.youtube.com/watch?v=uO8ngUpyzXk&t=243s).
- **Approximate cut pace.** Gemini counts 33 cuts over 497 s for the breakout and 15 over 314 s
  for the control, about 4.0 and 2.9 per minute. C3 estimates about 1.8 and 5.9 per minute for
  breakout and control, reversing the direction. These rough counts do not support a universal
  faster-cut rule. [C1 breakout](https://www.youtube.com/watch?v=M1S6S70pOJc&t=350s),
  [C1 control](https://www.youtube.com/watch?v=uO8ngUpyzXk&t=219s),
  [C3 breakout](https://www.youtube.com/watch?v=d85Yn97lSD0&t=0s),
  [C3 control](https://www.youtube.com/watch?v=moMVFruX764&t=0s).

## C4 found-footage pair

Both records pass their timeline checks. Breakout O-1nKkw0mjo has a 521 s actual runtime and
control wN0mbHF-wBE has a 635 s runtime. The breakout uses a fixed high black-and-white corridor
view around 24 s; a worker and then a pursuing figure enter from behind a pillar. A later observer
window shifts to an overhead camera view around 78 s. The control opens with a low static table view,
then a hand picks up the already-recording camera around 15 s. These are different in-scene camera
sources, one surveillance-like and one left recording in the home. [Breakout corridor](https://www.youtube.com/watch?v=O-1nKkw0mjo&t=24s),
[breakout observer window](https://www.youtube.com/watch?v=O-1nKkw0mjo&t=78s),
[control table](https://www.youtube.com/watch?v=wN0mbHF-wBE&t=0s),
[control pickup](https://www.youtube.com/watch?v=wN0mbHF-wBE&t=15s).

At about 308 s, the breakout alternates a low rover view with forward and rear views; the saved
craft note cannot determine whether the rear angle comes from a separate camera or a fast turn.
The model logs visible pursuit at 27 s and `first_scare_s` at 365 s, so the fields reflect different,
subjective event thresholds. [Breakout rover passage](https://www.youtube.com/watch?v=O-1nKkw0mjo&t=308s),
[early pursuit](https://www.youtube.com/watch?v=O-1nKkw0mjo&t=27s),
[logged first scare](https://www.youtube.com/watch?v=O-1nKkw0mjo&t=365s).

## L4 liminal pair

Both valid records pass their actual runtime checks at 489 s for breakout NB1pouwc3mM and 253 s
for control dVErTPC1Uf8, a large runtime mismatch. Both use tape preambles and recognizable
competition-themed iconography. The breakout pans to a clue around 16 s, then opens a dark doorway
into a large bright hall as music enters around 113 s. The control isolates a side door at 18 s,
uses a curved window to frame the arena at 41 s, and later peeks around a doorway at 218 s.
[Breakout clue](https://www.youtube.com/watch?v=NB1pouwc3mM&t=16s),
[breakout threshold](https://www.youtube.com/watch?v=NB1pouwc3mM&t=113s),
[control side door](https://www.youtube.com/watch?v=dVErTPC1Uf8&t=18s),
[control window](https://www.youtube.com/watch?v=dVErTPC1Uf8&t=41s),
[control doorway](https://www.youtube.com/watch?v=dVErTPC1Uf8&t=218s).

Model-estimated longest holds are about 132/489 s (27%) for the breakout and 66/253 s (26%) for
the control. Treat these ratios as approximate. The breakout has no labeled scare; the control's
first scare is logged at 243 s. The hold estimates are shot-level observations, not audience
results. [Breakout long hold](https://www.youtube.com/watch?v=NB1pouwc3mM&t=250s),
[control long hold](https://www.youtube.com/watch?v=dVErTPC1Uf8&t=68s),
[control scare](https://www.youtube.com/watch?v=dVErTPC1Uf8&t=243s).

## Standalone scenes excluded from paired patterns

- The C2 breakout's brief kitchen view uses refrigerator spill to outline foreground objects and
  leaves a deep-shadow area near the counter. The shot holds there before movement toward the
  camera. [C2 at 03:58](https://www.youtube.com/watch?v=_n8cVMtYkg0&t=238s).
- The L2 control begins with ambient party sound behind closed apartment doors and a mundane dated
  corridor at 6 s, then reaches an elevator at 36 s. Repeated keypads and flickering light lead into
  a long passage beyond the elevator threshold, overlapping premise-adjacent motifs. This is one
  example, with no saturation-frequency inference. [Corridor at 0:06](https://www.youtube.com/watch?v=rPCEUAbtfys&t=6s),
  [elevator at 0:36](https://www.youtube.com/watch?v=rPCEUAbtfys&t=36s).
- The A4 breakout isolates a lit doorway in the night exterior, then cuts indoors to an eye-level
  parent-child moment. Later, a long static doorway view holds a silhouette near 55 s. [A4 doorway](https://www.youtube.com/watch?v=MNJhZmC3Bhk&t=15s),
  [A4 later hold](https://www.youtube.com/watch?v=MNJhZmC3Bhk&t=55s).
- The A5 breakout holds a downward ground view from about 21 s for roughly 48 s while offscreen
  dialogue supplies story context. These two single sides illustrate different uses of withholding
  and provide no matched-performance inference. [A5 held view](https://www.youtube.com/watch?v=nuDc7CoRtUA&t=21s).

## Unpaired Lizardmeninc seed

The D1 seed record `l7OT0zV_Pd8` is valid with 504 s actual runtime. After a tape-stop transition,
the centered blank facade holds from about 19-34 s, leaving time to inspect its lack of entrances.
The crawlspace from 62-96 s restricts the frame to a flashlight cone; at 122 s the camera is set
down for a low, unattended view while rustling sounds offscreen. [Facade](https://www.youtube.com/watch?v=l7OT0zV_Pd8&t=19s),
[crawlspace](https://www.youtube.com/watch?v=l7OT0zV_Pd8&t=62s),
[unattended view](https://www.youtube.com/watch?v=l7OT0zV_Pd8&t=122s).

Later, a tilt up around 400 s finds stairs ending at the ceiling. After long quiet holds, tracking
distortion and a sound shift at 472 s introduce a face in the archway. C3 uses a related static,
unguarded camera interval at 151 s; this is an independent craft recurrence, with no comparison of
reach. [Stair ending](https://www.youtube.com/watch?v=l7OT0zV_Pd8&t=400s),
[late disruption](https://www.youtube.com/watch?v=l7OT0zV_Pd8&t=472s),
[C3 unattended frame](https://www.youtube.com/watch?v=d85Yn97lSD0&t=151s).

The second usable unpaired debut, D5 `S0x2llxEAjk`, opens with a desk lamp isolating a seated robot.
Around 198 s, a high camera view shows it turn while the operator faces the workbench.
[D5 opening](https://www.youtube.com/watch?v=S0x2llxEAjk&t=0s),
[D5 overhead view](https://www.youtube.com/watch?v=S0x2llxEAjk&t=198s).

## S2 short-film pair

Both records pass their timeline checks at 282 s for breakout UNdn8stiSc8 and 250 s for control
tfnJKqFxclc. Both open with aerial geography, then place a person on the ground. Around 19 s, the
breakout frames a worker opposite damaged infrastructure; its cause remains unsettled. Around 44 s,
it holds a quiet reaction during a familiar voicemail. [Breakout geography](https://www.youtube.com/watch?v=UNdn8stiSc8&t=0s),
[breakout anomaly](https://www.youtube.com/watch?v=UNdn8stiSc8&t=19s),
[breakout voicemail](https://www.youtube.com/watch?v=UNdn8stiSc8&t=44s).

The control brings a sign into sharp foreground while the protagonist stays soft around 9 s. Around
36 s and onward, doorway light and a tilted wide corridor contain the figure while a recorder voice
continues. The model logs first overt scare close in time at 163 s for the breakout and 154 s for
the control; those timing estimates sit within different short-film constructions. [Control foreground](https://www.youtube.com/watch?v=tfnJKqFxclc&t=9s),
[control corridor](https://www.youtube.com/watch?v=tfnJKqFxclc&t=36s),
[breakout scare](https://www.youtube.com/watch?v=UNdn8stiSc8&t=163s),
[control scare](https://www.youtube.com/watch?v=tfnJKqFxclc&t=154s).

Later breakout coverage cuts among searching, fog, and close physical reaction around 154 s. The
pair is descriptive evidence from one short-film match; cross-film genre effects remain uncertain.
[Breakout escalation](https://www.youtube.com/watch?v=UNdn8stiSc8&t=154s).

## L3 liminal pair

Both L3 records pass their saved timeline checks. The breakout goAU0lY64Qk has a 627 s actual
runtime; the control kMGDs-wVBow has a 744 s actual runtime. Both are described with eye-level,
first-person movement through tiled water beneath repeated overhead lights. The breakout pans around
24 s to reveal a monumental feature in the water; the control's camera approaches and holds on a
similar giant-head motif around 530 s. This is a shared composition and motif reported at very
different points in longer videos. [Breakout opening](https://www.youtube.com/watch?v=goAU0lY64Qk&t=0s),
[breakout reveal](https://www.youtube.com/watch?v=goAU0lY64Qk&t=24s),
[control opening](https://www.youtube.com/watch?v=kMGDs-wVBow&t=0s),
[control motif](https://www.youtube.com/watch?v=kMGDs-wVBow&t=530s).

The selection marks the control as possibly a compilation. Its title and abrupt transitions among
distinct environments limit direct comparison of pacing and continuity with the breakout. The
shared motif is one observation from this pair and does not establish a broader pattern.
Curated L3 selection (`../../_work/viral-study/selection.json`),
[control transition](https://www.youtube.com/watch?v=kMGDs-wVBow&t=54s).

## Cross-pair timing caveat

The eight completed pairs show mixed first-anomaly timing: L1 logs the breakout earlier (52 s) than
its control (165 s); C3 (26 vs 11 s) and C1 (35 vs 6 s) log the control earlier; A1 logs the
breakout earlier (13 s vs 134 s); L3 (25 vs 61 s), C4 (27 vs 59 s), S2 (19 vs 105 s), and L4
(16 vs 41 s) log the breakout earlier. The C1 control's
6 s event is a brief silhouette and its 115 s scare label is uncertain as described above.
[L1 breakout](https://www.youtube.com/watch?v=Y3KdMKHKCbI&t=52s),
[L1 control](https://www.youtube.com/watch?v=xoC06C069QM&t=165s),
[C3 breakout](https://www.youtube.com/watch?v=d85Yn97lSD0&t=26s),
[C3 control](https://www.youtube.com/watch?v=moMVFruX764&t=11s),
[C1 breakout](https://www.youtube.com/watch?v=M1S6S70pOJc&t=35s),
[C1 control](https://www.youtube.com/watch?v=uO8ngUpyzXk&t=6s),
[A1 breakout](https://www.youtube.com/watch?v=gZ493iWRbnk&t=13s),
[A1 control](https://www.youtube.com/watch?v=-Br4dCqkshg&t=134s),
[L3 breakout](https://www.youtube.com/watch?v=goAU0lY64Qk&t=25s),
[L3 control](https://www.youtube.com/watch?v=kMGDs-wVBow&t=61s),
[C4 breakout](https://www.youtube.com/watch?v=O-1nKkw0mjo&t=27s),
[C4 control](https://www.youtube.com/watch?v=wN0mbHF-wBE&t=59s),
[S2 breakout](https://www.youtube.com/watch?v=UNdn8stiSc8&t=19s),
[S2 control](https://www.youtube.com/watch?v=tfnJKqFxclc&t=105s),
[L4 breakout](https://www.youtube.com/watch?v=NB1pouwc3mM&t=16s),
[L4 control](https://www.youtube.com/watch?v=dVErTPC1Uf8&t=41s). These sixteen videos and a model-labeled
event measure do not support a universal faster-opening rule.

## A1 analog pair

Both A1 records are valid. Actual runtimes are 204/207 s, and timeline checks pass with latest times
of 202/207 s. Both use a warning-card hook. The breakout centers high-contrast pictograms with
synthetic tones, then switches visual color/category around 13 s. The control holds EAS typography
through 30 s, with alert tones through 15 s before voice narration. [Breakout opening](https://www.youtube.com/watch?v=gZ493iWRbnk&t=0s),
[breakout visual switch](https://www.youtube.com/watch?v=gZ493iWRbnk&t=13s),
[control card](https://www.youtube.com/watch?v=-Br4dCqkshg&t=3s),
[control held card](https://www.youtube.com/watch?v=-Br4dCqkshg&t=30s).

Later, the control repeats a 4:3 camera cycle with offscreen footsteps and an unavailable channel.
Near the ending, the breakout holds on grainy black from about 193 s; the control activates the
previously unavailable view and a figure fills frame around 198 s. This pair offers different
resolution choices within an alert-broadcast setup. [Control cycle](https://www.youtube.com/watch?v=-Br4dCqkshg&t=99s),
[offscreen footsteps](https://www.youtube.com/watch?v=-Br4dCqkshg&t=132s),
[breakout ending](https://www.youtube.com/watch?v=gZ493iWRbnk&t=193s),
[control reveal](https://www.youtube.com/watch?v=-Br4dCqkshg&t=198s).

The model logs first scare at 46 s for the breakout and 198 s for the control. The breakout's 46 s
label coincides with horizontal tracking bars and static after a face graphic. The craft note does
not describe a new threat appearing in that instant, so the scare label deserves qualification.
The four prior completed pairs logged a later or absent breakout scare. [Breakout at 0:46](https://www.youtube.com/watch?v=gZ493iWRbnk&t=46s),
[control at 3:18](https://www.youtube.com/watch?v=-Br4dCqkshg&t=198s).

## First-scare timing across eight pairs

The model logs first-scare times in breakout/control order as C1 364/115 s, C3 197/11 s, L1
206/184 s, L3 none/183 s, A1 46/198 s, S2 163/154 s, C4 365/179 s, and L4 none/243 s. C1's control event at 115 s remains ambiguous because
its craft note does not identify a clearly visible entity. C3's breakout label also differs across
runs, with historical v3 at 173 s and the expanded study at 197 s. A1's 46 s label is a static/tracking
transition and needs the qualification above. [C1 breakout](https://www.youtube.com/watch?v=M1S6S70pOJc&t=364s),
[C1 control](https://www.youtube.com/watch?v=uO8ngUpyzXk&t=115s),
[C3 breakout](https://www.youtube.com/watch?v=d85Yn97lSD0&t=197s),
[C3 control](https://www.youtube.com/watch?v=moMVFruX764&t=11s),
[L1 breakout](https://www.youtube.com/watch?v=Y3KdMKHKCbI&t=206s),
[L1 control](https://www.youtube.com/watch?v=xoC06C069QM&t=184s),
[L3 control](https://www.youtube.com/watch?v=kMGDs-wVBow&t=183s),
[A1 breakout](https://www.youtube.com/watch?v=gZ493iWRbnk&t=46s),
[A1 control](https://www.youtube.com/watch?v=-Br4dCqkshg&t=198s),
[S2 breakout](https://www.youtube.com/watch?v=UNdn8stiSc8&t=163s),
[S2 control](https://www.youtube.com/watch?v=tfnJKqFxclc&t=154s),
[C4 breakout](https://www.youtube.com/watch?v=O-1nKkw0mjo&t=365s),
[C4 control](https://www.youtube.com/watch?v=wN0mbHF-wBE&t=179s),
[L4 control](https://www.youtube.com/watch?v=dVErTPC1Uf8&t=243s).

A practical hypothesis for the pilot is to establish what deserves attention early, then allow time
for that scene to develop before a threat-driven shock. This is directional guidance from eight small,
mixed pairs. The records include no retention evidence and support no causal claim.

## Craft synthesis across five earlier complete pairs

The saved `study` records classify C1 and L3 as text-card narration on both sides, L1 as none on both
sides, A1 as both, and C3 as voiced for the breakout and both for the control. These categories
describe model labels. For card timing, the model estimates 46 words over 598-615 s in L3 breakout
`goAU0lY64Qk` and 15 words over 183-191 s in C1 breakout `M1S6S70pOJc`. Both estimates warrant
careful review. A two-second final pilot card deserves timing in a future animatic; these examples
do not establish a script or card-length rule. [L3 card](https://www.youtube.com/watch?v=goAU0lY64Qk&t=598s),
[C1 card](https://www.youtube.com/watch?v=M1S6S70pOJc&t=183s).

The model tags camera grammar differently across the set. It labels both L1 records handheld POV,
C3 breakout `d85Yn97lSD0` handheld and control `moMVFruX764` mixed with a fixed CCTV interval around
183 s, L3 breakout `goAU0lY64Qk` animated while using first-person movement, and A1 breakout
`gZ493iWRbnk` broadcast-TV with a mixed-camera control. C1's pair is labeled handheld. These are
record-specific labels rather than a shared format rule. [C3 CCTV shift](https://www.youtube.com/watch?v=moMVFruX764&t=183s),
[L3 first-person opening](https://www.youtube.com/watch?v=goAU0lY64Qk&t=0s),
[A1 broadcast opening](https://www.youtube.com/watch?v=gZ493iWRbnk&t=0s).

The saved records place threat visibility and endings at different points. L1 marks both videos as
glimpses, with their late threats around 206/184 s; L3 marks no active entity in the breakout and a
clear control reveal at 183 s; C1 marks the control's clear reveal at 257 s. Endings range from L1's
cliffhanger/ambiguous quiet, through C3's cut-after-scare/cliffhanger, C1's cliffhanger/reveal, and
A1's cliffhanger/cut-after-scare, to L3's death-or-capture card and cut-after-scare. Lore is carried by recurring record-specific clues,
including L1's locked-space/turntable trail, C1's message trail, and C3's procedure and missing-camera
motifs. These five pairs supply examples for discussion, not generalizations. [L1 reveal](https://www.youtube.com/watch?v=Y3KdMKHKCbI&t=206s),
[L3 control reveal](https://www.youtube.com/watch?v=kMGDs-wVBow&t=183s),
[C1 control reveal](https://www.youtube.com/watch?v=uO8ngUpyzXk&t=257s),
[C3 unavailable-camera sequence](https://www.youtube.com/watch?v=moMVFruX764&t=183s),
[A1 ending](https://www.youtube.com/watch?v=gZ493iWRbnk&t=189s).

## Title packaging counts

Offline counts use breakout/control/unpaired order across 20/20/5 titles. VHS appears 2/2/0;
found footage appears 5/4/0 when spelling variants and optional whitespace or hyphen are included;
the strictly singular phrase appears 4/4/0. Curated selection (`../../_work/viral-study/selection.json`),
discovery metadata (`../../_work/viral-study/discovery/discovery.json`).

Analog horror appears 6/4/1, with two breakout-only title-label differences in A2 and A5. Backrooms
appears 5/5/1 and is shared across both sides of C4 and L1-L4; Poolrooms appears 1/2/1. FNAF appears
2/2/0, and both sides of C2 and C3 include VHS and FNAF. L3's control may be a compilation, so that
pair's packaging count remains provisional. Curated selection (`../../_work/viral-study/selection.json`),
discovery metadata (`../../_work/viral-study/discovery/discovery.json`).

These are descriptive title counts, with no performance interpretation. Thumbnail and comment
results remain pending. Curated selection (`../../_work/viral-study/selection.json`),
discovery metadata (`../../_work/viral-study/discovery/discovery.json`).

## Coverage and limits

Title counts are summarized above; this handoff has not assessed their relationship to views.
Thumbnail descriptions, comment-derived audience peaks, and audience retention data are
pending; no claims are made about them. Continue appending pair-level findings as valid expanded
records arrive, retaining exact coverage counts and recording model/timing disagreements as
uncertainty rather than smoothing them away.
