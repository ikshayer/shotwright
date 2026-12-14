# Spike findings

Between October and December 2026, Shotwright was built on 32 research spikes: short, measured experiments that
each answered one question before the code committed to an approach. The spike folders were removed from the tree
in December 2026, once nothing in the code needed them. This page keeps what they found.

Each section gives the question, the verdict, the numbers that still matter, what lost and why, what it led to,
and whether it still holds. The full reports stay in git history: every section ends with the
`git show 228533a:spikes/...` command that prints the original.

Two kinds of spike material were moved rather than summarised:

- The filmmaking research from spike 32 (technique cards, execution notes, the professional source register and
  the horror sound design report) is in [`docs/filmmaking-knowledge/`](filmmaking-knowledge/). The skills and the
  MCP guidance resources cite it.
- The MiniMax H3 creator prompt run from spike 22 is in
  [`orchestrator/adapters/minimax_h3/`](../orchestrator/adapters/minimax_h3/), beside the adapter that uses it.
- The creator's intent and review brief from spike 23 is
  [`orchestrator/adapters/qwen/CREATOR_INTENT_AND_REVIEW.md`](../orchestrator/adapters/qwen/CREATOR_INTENT_AND_REVIEW.md),
  beside the Qwen review adapter.

The runtimes some spikes installed (the H3 runtime, the Qwen review environment, the IndexTTS-2 checkout) were never
tracked. They stay in their ignored `spikes/*/_work/` folders, where `orchestrator/platform/runtime_locations.py`
still finds them when no `runtime_dir` setting points elsewhere.

Some later facts supersede what a spike recorded. FLUX image generation, Piper speech, the review rubric and
FilmCraft were all removed in December 2026; each section says so where it applies. Where two spikes disagree, the
section names both readings rather than picking one.

There is no spike 21.

## 01 — PostProfile determinism and the overlay clock
- **Question:** Can the degradation chain (`PostProfile`, an FFmpeg filter graph that turns a clean master into CCTV footage) produce byte-identical output from the same seed, and is the burned-in clock model correct?
- **Verdict:** Yes. 10/10 checks passed on both test profiles (`dvr-2005` 640x480 at 12 fps; `cif-lowlight` 352x288 at 10 fps). x264 at `threads=auto` was byte-identical across runs, so determinism does not require single-threaded encoding (same machine and build only).
- **Numbers that still matter:** FFmpeg `noise` caps `all_seed` at INT32_MAX (2,147,483,647); a larger derived seed makes FFmpeg fail. A 6-frame drop at 12 fps gives one 0.583333 s (7/12) clock jump; at 10 fps, 0.7 s. PTS deltas alternate 0.083333/0.083334 s, so assert timing with a half-frame tolerance. FFmpeg `loop` `start=41` repeats 0-based frame 40, so the graph builder adds 1. That is a property of the pinned build, so re-run this spike on any FFmpeg upgrade before re-blessing golden hashes.
- **Rejected / failed:** Overlay computed from output PTS (a dropped window leaves no trace). Overlay burned last (stays crisp, a believability tell). Freeze that inserts frames (replaced by a length-neutral replace). Trusting `FRAME_RATE`/`TB` in `setpts` (gave 0,1,2,2,4,5,5,6); set `settb` explicitly. A schedule written for 12 fps reused at 10 fps was silently ignored by `loop`; now rejected at load.
- **Led to:** FR-21, AT-05, AT-14 and the `PostProfile` runner (`orchestrator/adapters/postprofile/`, which still exists and uses `settb` and an `all_seed_max` clamp via `INT32_MAX`).
- **Status:** current (its rules are encoded in the postprofile adapter).
- **Full report:** `git show 228533a:spikes/01_postprofile_determinism/FINDINGS.md`

## 02 — Eevee render budget and first end-to-end slice
- **Question:** What does a Blender Eevee render cost on this machine, how much disk does it use, and does the degradation chain work on real footage?
- **Verdict:** Cost is set by resolution x samples x frame count, not scene complexity. The degradation chain works. The dominant believability risk is flat, undressed content, not the filters.
- **Numbers that still matter:** The pin was wrong: Blender 5.2.0 LTS (`D:\Blender`) is correct; 4.4.0 cannot open the project assets. Eevee engine id is `BLENDER_EEVEE` on 5.2 and `BLENDER_EEVEE_NEXT` on 4.4. At 1280x960, 32 samples per pixel (spp): dojo (9 objects) 0.59 s/frame vs bowling arena (849 objects) 0.71 s/frame. Synthetic interior: flat 0.452 s/frame, with raytraced reflections 0.566, with volumetric haze 0.569 (+3.6%); sustained over 120 frames 0.56-0.63 s/frame, i.e. 8.5 min for a 15 s shot at 60 fps (4.3 min at 30 fps, 3.5 min at 24 fps). An 8-frame test showed volumetrics at +95%, wrong because of warm-up. Storage per second of footage: PNG 62.1 MB, FFV1 master 13.3 MB, delivered DVR mp4 about 0.005 MB (static scene, so not representative of moving content).
- **Rejected / failed:** Short timing runs (overstate cost). Arithmetic disk estimate (~40 GB vs 7.4 GB measured for 12 shots x 15 s x 3 versions). Camera at a bounding-box corner with random clutter (a prop blocked the lens; needs a clearance check).
- **Led to:** The 60 fps master (frame rate is post-only), per-project measured disk ceiling (FR-26), framing check (FR-29), and the push towards sourced textures and dressing. The 0.56-0.63 figure was later superseded (see 06).
- **Status:** partly superseded: per-frame cost by spike 06 (0.323-0.373 s/frame at the master); the rest is current.
- **Full report:** `git show 228533a:spikes/02_render_budget/FINDINGS.md`

## 03 — FLUX.2 klein 4B fit and the first GPU lease
- **Question:** Does the FLUX.2 klein 4B image model fit the 11.94 GB laptop GPU, and does GPU memory release cleanly?
- **Verdict:** It fits (all four configurations completed), but only because ComfyUI loads, uses and frees the text encoder before loading the diffusion model. NVML (the NVIDIA device-memory query) cannot measure what a job needs. Worker respawn is mandatory after a CUDA error. This is FLUX-specific content; the ComfyUI and lease lessons survive.
- **Numbers that still matter:** 27-48 s per 4-step still including model load. Weights 7.22 + 3.58 + 0.31 = 11.11 GB (fp4 encoder) or 15.6 GB (full encoder). NVML peaks varied 9.16-11.72 GB for the same job; `--reserve-vram 6/8` did not cap them. `POST /free` after success: under the floor in 0.5 s. After a CUDA error: 60 s timeout, 6.44 GB still held. ComfyUI boot: 33.5 s with `--disable-all-custom-nodes` vs 150.5 s with the ambient node set. Pinned: euler, `Flux2Scheduler` 4 steps, `CFGGuider` cfg 1.0.
- **Rejected / failed:** NVML as a per-job peak instrument. A third-party node (smZNodes) patched core sampling and caused an opaque CUDA error. `onnxruntime-gpu` 1.18.0 is broken under numpy 2 (breaks the kornia import chain). At `--reserve-vram 8`, `VAEDecode` failed with "bad allocation" at 1024x1024.
- **Led to:** Launching ComfyUI with `--disable-all-custom-nodes` plus a whitelist (still in `orchestrator/adapters/comfyui/runtime.py`); the resident worker plus measured GPU lease (`orchestrator/jobs/lease.py`); respawn-on-failed-release.
- **Status:** FLUX parts removed (image generation removed December 2026); the ComfyUI/lease findings are current.
- **Full report:** `git show 228533a:spikes/03_flux_fit/FINDINGS.md`

## 04 — Geometry conditioning: the planned mechanism was wrong
- **Question:** Can a grey-box Blender render steer FLUX.2 klein to hold camera geometry (ControlNet depth, as the PRD assumed)?
- **Verdict:** No. FLUX.2 klein has no ControlNet path here, and `ReferenceLatent` is style/content conditioning, not structural control. Partial-denoise img2img holds only coarse layout, so it is a look tool, not a continuity tool. Continuity-critical shots belong to Blender.
- **Numbers that still matter:** Img2img on an 8-step schedule: 4/8 denoise unchanged grey-box, 6/8 still grey-box, 7/8 (about 87.5%) full CCTV look with coarse layout kept; the band is narrow and high. Seed 20051114, 1280x960. Plain `VAEDecode` fails with "bad allocation" at 1280x960; `VAEDecodeTiled` (tile 512, overlap 64) works reliably. FLUX prompt-only gave a convincing CCTV still in about 30-60 s vs 8.5 min per 15 s Blender shot.
- **Rejected / failed:** Depth ControlNet (no FLUX.2 ControlNet exists). `ReferenceLatent` of the grey-box (output was essentially the same as the control). Low denoise (below about 0.8 nothing happens).
- **Led to:** Spike 07 (project the generated still onto geometry); tiled VAE decode as the low-memory fallback (`VAEDecodeTiled` still appears in `orchestrator/adapters/comfyui/workflow.py`).
- **Status:** superseded and mostly historical; FLUX image generation was removed in December 2026.
- **Full report:** `git show 228533a:spikes/04_geometry_conditioning/FINDINGS.md`

## 05 — Voice: what the creator's ear rejected
- **Question:** Which text-to-speech (TTS) approach gives believable diegetic (in-scene) speech through a camera microphone?
- **Verdict:** IndexTTS-2 for in-scene speech, generated as whole committed takes, structured afterwards by a `PerformanceEdit`, then degraded through an `AudioPostProfile`. Band-limiting hides timbre tells, not poor performance (prosody). Piper was kept only for processed sources (PA, answering machine).
- **Numbers that still matter:** Chatterbox `exaggeration` is a pitch dial: median F0 154 / 115 / 175 / 300 Hz at 0.50 / 0.60 / 0.75 / 0.95. IndexTTS-2 calm median F0 108-114 Hz; afraid 0.4 = 172, 0.7 = 206-235, 1.0 = 266 Hz (1.0 reads as a yelp). Widened pauses: 203 -> 1100 ms, 146 -> 760 ms, 124 -> 470 ms. IndexTTS-2 load 42-53 s, RTF (real-time factor, compute time / audio time) about 1.2-3.4; Chatterbox 196 s load, RTF about 6.3 (CPU); Piper about 2 s, RTF about 0.2. Loading failed twice at 6.0 GB free of 31.1 GB RAM (`gpt.pth` is 3.3 GB loaded via CPU); succeeded at 13.6 GB free. Licence: IndexTTS-2 grants a worldwide royalty-free licence, with a separate licence needed only above 100 M monthly users or RMB 1 bn revenue.
- **Rejected / failed:** Chatterbox (identity drift, pitch rises with emotion). Per-fragment generation (short autoregressive inputs degrade). A "reject F0 outside male band" rule (rejects genuine fear; use the calm baseline instead).
- **Led to:** `orchestrator/adapters/tts/` (IndexTTS-2), `perfedit/`, `audiopost/`; a RAM precondition check; FR-16 licence-text rule. Later voice work: Ming-3 was judged "very artificial".
- **Status:** historical; Piper TTS was removed in December 2026 and Chatterbox is gone from `orchestrator/`; IndexTTS-2, `PerformanceEdit` and `AudioPostProfile` remain.
- **Full report:** `git show 228533a:spikes/05_voice/FINDINGS.md`

## 06 — Phase 1 acceptance runs (three)
- **Question:** Does the full CLI-driven chain (project -> scene -> master -> degrade) run end to end on real hardware, and what does it cost?
- **Verdict:** Run 1 rendered 900 frames that were all identical (nothing animated, nothing assembled). Run 2 fixed that (event at frame 480, one assembled FFV1 master) and exposed the box-proxy figure. Run 3 produced the first delivered CCTV clip with valid receipts; criterion 5 (integrated anomaly) was the binding failure.
- **Numbers that still matter:** Grey box, 1280x960, 32 spp: 0.323 s/frame (900 frames, median gap 0.322 s); 294.8 s render; VRAM 1936.75 -> 3041.785 MB (+1105 MB); EXR 1.96 MB/frame, 1.76 GB per 15 s shot. Master assembly (FFV1, `-threads 1`) about 690 s (about 0.77 s/frame); FFV1 master 2.40 GB; 4.16 GB per 15 s shot, about 9 shots in the default 40 GB ceiling. Run 3: living room 0.373 s/frame (median over 899 gaps, max 0.592), `render-master` 628.4 s, `build-scene` 0.281 s; delivered 640x480, 12 fps, 90 KB, 14.5 s (six dropped frames). A 120-frame harness reading of 0.819 s/frame was an outlier; 0.32-0.37 s/frame is the real cadence. Compare decoded pixels, never EXR bytes.
- **Rejected / failed:** File-hash comparison of EXRs (metadata differs). Receipt pointing at one EXR instead of an assembled video. Persisted job progress stayed 0.0 for the whole render. Throughput-floor units depend on shot duration.
- **Led to:** Master assembly into one `master.mkv`; font as a profile field (`overlay.font_relative`, assets/fonts/overlay.ttf); duration-aware progress; humanoid figure work (14). Open item not tested: `-slices` for faster deterministic FFV1 encode (orchestrator/adapters/blender/runner.py still passes `-threads 1`).
- **Status:** historical; superseded by 15 for the exit run. Its references to rubric scoring refer to the removed rubric.
- **Full report:** `git show 228533a:spikes/06_phase1_acceptance/FINDINGS.md`

## 07 — Texture projection: generated still onto room geometry
- **Question:** Does projecting a generated FLUX still onto the room's meshes beat the Blender baseline on believability?
- **Verdict:** Projection wins on a locked camera (baseline FAIL, projected and generated-only PASS on criterion 2, clean and degraded) but is a backdrop technique, not a scene technique. It cannot integrate an anomaly, and a second camera collapses. Not adopted as the scene method.
- **Numbers that still matter:** Baseline 38.0-45.0 s/cold frame, VRAM 2,270 -> 3,364 MiB (+1,094). Generated-only 189.2 s overall (51.5 s prompt), 2,270 -> 10,719 MiB (+8,449). Projected: generation plus 34.6-35.3 s/cold frame, +1,080 MiB. DVR encodes 4.3/5.8/5.5 s. The first startup failed after 191.7 s with lost telemetry. Cold-frame times must not be compared with the 0.323 s/frame sustained cadence.
- **Rejected / failed:** Emissive projection (ignores lighting, so exposure and practical-light fields become no-ops). Second camera view (streaks, black gaps). Figure proxy (floats, no contact shadow, depth disagrees with the image). A hybrid (project far surfaces, keep the anomaly as real geometry) was suggested but never tested.
- **Led to:** The decision to keep geometry as the scene and improve Blender surfaces and dressing (spike 08). Left an open question whether one shot can pass criteria 2 and 5 together.
- **Status:** historical; FLUX generation was removed in December 2026.
- **Full report:** `git show 228533a:spikes/07_texture_projection/FINDINGS.md`; `git show 228533a:spikes/07_texture_projection/CONTRACT.md`

## 08 — Procedural living room
- **Question:** Can a procedural (code-built, no external assets) living room pass the "plausible everyday place" criterion?
- **Verdict:** Substantially improved but contested: the orchestrator scored a conservative FAIL, an independent review scored PASS; creator judgement was left unresolved. Gains came from real openings and trim, grounded connected furniture, and unblocked practical lights; generic noise alone did little.
- **Numbers that still matter:** Camera position (-2.48, -1.85, 2.25), target (0.2, 0.5, 0.2), 12 mm lens, 3200 K. Matched 120-frame runs at 1280x960/32 spp: grey box 135.797 s wall, 0.818798 s/frame mean; living room 142.844 s, 0.857008 s/frame (+4.7%); VRAM delta +1100.0 / +1102.0 MiB. Frames 1/60/120 were pixel-identical within each run. The historical 0.323 s/frame was not reproduced (see 06 for the later reconciliation). A concurrent Blender process contaminated two earlier runs. Seat height fixed from 0.805 m to 0.52 m.
- **Rejected / failed:** First version (slab bookcase, hovering TV, false doorway, lamp inside an opaque fixture). Brightening a blocked lamp (clipped the shade, no pool).
- **Led to:** `american_living_room()` in `orchestrator/adapters/blender/scene.py` (exists) with additive material, geometry and light fields; the default composition builder in `orchestrator/service/compose.py`; `synthetic_interior()` kept unchanged (canonical plan hash).
- **Status:** current (the builder is in use); the look verdict is historical.
- **Full report:** `git show 228533a:spikes/08_living_room/FINDINGS.md`; `git show 228533a:spikes/08_living_room/IMPLEMENTATION_NOTES.md`; `git show 228533a:spikes/08_living_room/ITERATIONS.md`

## 09 — Low-key living room
- **Question:** Can a dark, single-practical-light "low-key" look be added to the living room to match the creator's night-footage references?
- **Verdict:** Iteration 04 selected, as the opt-in `american_living_room(look="low_key")`. It reads as directional lighting but is still CG and darker than the key reference (near-black 52.4% vs 25.5%).
- **Numbers that still matter:** World strength 0; wood panels width 0.18, seam 0.003, texture scale (10, 10, 0.3); camera profile monochrome, 6500 K, EV 0, 20 mm lens. Bright benchmark 92.672 s wall, 0.4300168 s/frame (reference 0.373). Test suite 1446 passed, 34 skipped, 278.03 s. Final iteration-04 telemetry was lost (usage limit), so its fragments (NVML 2381.8/4635.6/+2253.8 MiB; 0.429 s then 0.635 s per frame) are unverified and should not be cited.
- **Rejected / failed:** Iteration 01 (all black: the light sat inside a closed cone). 02 (too occluded). 03 (too bright, glare).
- **Led to:** The low-key look in `scene.py` (`low_key` exists) and spikes 10-11.
- **Status:** current for the builder; look verdict superseded by 11.
- **Full report:** `git show 228533a:spikes/09_low_key/FINDINGS.md`

## 10 — One episode, two camera styles
- **Question:** Can one episode switch camera profile, degradation profile and scene lighting per shot via the real CLI?
- **Verdict:** Yes, shown for camera profile, post profile and scene look (5 s shots). Not shown across an assembled timeline (done in 13).
- **Numbers that still matter:** `a-dvr` vs `b-lowlight`: render-master 242.2 s vs 159.8 s (low-key 34% faster); degrade-media 137.0 s vs 49.8 s; build-scene 0.265 / 0.297 s. Delivered: 640x480 SAR 1:1, 12 fps, 4.500 s, 37 KB vs 352x288 SAR 12:11, 10 fps, 5.000 s, 61 KB; both DAR 4:3 (checked with ffprobe). The DVR profile drops six frames, hence 4.5 s. The burned-in battery indicator is noised with the image by design (creator's ruling).
- **Rejected / failed:** The claim "no clipped highlight, so raise the practical" was wrong (disproved in 11). An `on_playback` HUD was ruled out for the battery indicator.
- **Led to:** Spike 11; per-shot routing; the `Consumer-2002` handheld profile was flagged as unbuilt (motion appears in 12).
- **Status:** historical; its diagnosis is superseded by 11.
- **Full report:** `git show 228533a:spikes/10_two_styles/FINDINGS.md`

## 11 — The low-key gap was midtones, not highlights
- **Question:** Why does the delivered low-light clip still not look like the references?
- **Verdict:** Spike 10's diagnosis was wrong. The frame had too many crushed blacks (no readable midtones), not too few clipped highlights. Measure pixel histograms rather than judging by eye.
- **Numbers that still matter:** Clipped (>=95% luminance) / near-black (<=5%): reference 134126 0.068% / 32.02%; reference t1385 0.408% / 40.91%; spike-10 delivered 0.256% / 54.75%; master 0.016% / 53.41%. After a second window practical (window at x = -0.77): master 0.014% / 37.97%; delivered 0.248% / 44.94%. The degradation chain adds about 7 points of near-black, so a 32% delivered target implies a master near 25%.
- **Rejected / failed:** Spill light behind the rear wall (occluded; 53.41 -> 53.27%). Emissive window pane (Eevee emissive surfaces are visible but do not illuminate; clipping jumped to 1.499%). Both are the same occluded-or-non-light failure as spike 09.
- **Led to:** A second motivated practical in the low-key room; `test_low_key_room.py` assertions rewritten (not "exactly one practical", but "every light is a named practical, world fill zero").
- **Status:** current as measurement method and technique; room still darker than reference.
- **Full report:** `git show 228533a:spikes/11_midtones/FINDINGS.md`

## 12 — Does handheld motion reach the pixels?
- **Question:** Do handheld camera shots actually render with motion, against a locked CCTV control?
- **Verdict:** Defect 1 (every handheld shot failed to render) was found and fixed; Defect 2 (no motion on shots shorter than the keyframe interval) was found and NOT fixed in this spike. The locked control produced identical frames.
- **Numbers that still matter:** 120 frames at 1280x960/32 spp: handheld 93.2 s, locked 109.8 s. Keyframe interval 2-4 s; a 2 s shot got two identical keyframes ([-2.4774, -1.8641, 2.2547] at frames 1 and 120), so the 4-frame check gave one pixel hash for both shots.
- **Rejected / failed:** Validating the stored plan's derived camera keyframes as caller input (the producer/consumer persistence-boundary bug). Suggested but not applied: clamp the interval to a fraction of the shot duration.
- **Led to:** `_load_scene_spec` in `orchestrator/service/compose.py` strips camera animation before validating; `orchestrator/adapters/blender/scene.py` still carries the "caller-supplied camera keyframes are unsupported" gate and `motion_seed`. Whether the short-shot fix was later applied was not checked.
- **Status:** current for the defect-1 fix; defect 2 status unknown.
- **Full report:** `git show 228533a:spikes/12_handheld/FINDINGS.md`

## 13 — Assembling an episode cut
- **Question:** Can two delivered shots be assembled into one approved, playable episode cut?
- **Verdict:** Initially blocked by three problems, all then closed: `Episode.shot_ids` never populated; no API/CLI operation for approval or assembly; nothing advanced a shot through its lifecycle (every shot stayed `draft`). A seventh defect (timeline used intended, not delivered, durations) was fixed too. The cut assembled.
- **Numbers that still matter:** Cut: h264, 640x480, SAR 1:1, DAR 4:3, 12 fps, 114 frames, 9.500 s, 150 KB, assembled in 4.11 s. Entries: `a-dvr` 0.0-4.5 s, `b-lowlight` 4.5 s + 5.0 s. Lifecycle: draft -> planned -> blocking -> building -> review -> approved -> stale.
- **Rejected / failed:** Timeline durations from `Shot.duration_sec` (should come from degraded receipts' `frame_count` and `output_fps` as an exact pair).
- **Led to:** `orchestrator/service/timeline.py` (`compose_timeline`, `assemble_episode`), `service/approval.py` (`approve_shot`), `domain/state.py`; the finishing and cut-assembly API operations (`orchestrator/api/CUT_ASSEMBLY_CONTRACT.md`, `FINISHING_STEPS_CONTRACT.md`); a recurring lesson that seams between well-tested halves go untested.
- **Status:** historical; its open items (no API for approve/assemble, no `review -> rejected` writer, no output FPS/duration check) were not individually re-verified against the current code.
- **Full report:** `git show 228533a:spikes/13_episode_cut/FINDINGS.md`

## 14 — FR-20 humanoid silhouette
- **Question:** Can the box-proxy anomaly be replaced by a humanoid silhouette that reads as a person at CCTV resolution?
- **Verdict:** Yes, in shadow against the bright window: at 1280x960 it reads clearly as a person, at 352x288 less immediately (head and upper body carry it) but still more person than furniture. It remains a simplified procedural silhouette.
- **Numbers that still matter:** Sample frame 211 (3.5 s), midpoint of a 2 s `linear_walk_path` starting at 2.5 s. Envelope 1.8 m high, 0.5 m wide, 0.35 m deep; min distance 2.0 m, max projected height 400 px. Blender render 43.4 s (before) and 43.6 s (after), Blender 5.2.0 LTS, `BLENDER_EEVEE`, RTX 5070 Ti Laptop. Proportions (torso 0.62W/0.72D/0.46H sphere, head 0.42W/0.56D/0.14H, and so on) are unmeasured placeholders.
- **Rejected / failed:** The tall rectangular box proxy (read as furniture).
- **Led to:** The humanoid figure used in 15; later figure/asset work (`orchestrator/adapters/FIGURE_ASSET_CONTRACT.md`, `ANOMALY_CONTRACT.md`).
- **Status:** historical; later asset-based figures may supersede the procedural silhouette (not verified).
- **Full report:** `git show 228533a:spikes/14_figure/FINDINGS.md`

## 15 — Phase 1 exit run and scoresheet
- **Question:** Does the pipeline deliver a rubric-passing 15 s shot through the real CLI, with a traceable provenance chain?
- **Verdict:** PASS on the §4.3 believability rubric, pre-scored by the orchestrator and awaiting creator ratification: 7 samples all at least 4/5, criterion 3 (no unmotivated movement) passed on all. Criterion 5 failed on two of three anomaly samples because of staging (frame-edge clipping, then a dark room), not figure geometry.
- **Numbers that still matter:** `build-scene` 1.83 s, `render-master` 488.50 s, `degrade-media` 163.73 s. Delivered h264 352x288, SAR 12:11, DAR 4:3, 10 fps, 150 frames, 15.000 s, 153 KB (profile `low-light-bw`, event at 8.0 s). Right-third mean luminance: neutral 26.1 +/- 0.1; 8.4 s 22.68; 9 s 23.59; 12 s 25.99. Rubric rule: at least 4 of 5 on at least 80% of samples, criterion 3 mandatory; sampling every 3 s plus the first anomaly beat plus the longest neutral interval.
- **Rejected / failed:** The walk path [1.5, -1.0, 0] -> [1.5, 1.5, 0] (crosses the unlit right side and starts at the frame edge). Recommended restaging in front of the lit window; one parameter and one render, not run.
- **Led to:** Phase 1 exit; provenance chain accepted as the "traceable source package" (scene, master and degraded receipts with sha256, engine build, profile semver, filter-graph hash, pinned binaries; append-only journal).
- **Status:** historical. The rubric was removed in December 2026 (no `score_rubric` code remains in `orchestrator/`). Still open at the time: scene not authored from the Script (FR-04).
- **Full report:** `git show 228533a:spikes/15_phase1_exit/FINDINGS.md`

## 16 — TRELLIS2 as a 3D asset source
- **Question:** Can a single generated reference image become a textured `.glb` mesh (via TRELLIS2, an image-to-3D model run in ComfyUI) that Blender imports at the project's 1.8 m figure envelope (FR-20), and what does it cost on this machine?
- **Verdict:** Yes. FLUX reference image -> TRELLIS2 -> textured `.glb` -> Blender worked end to end. TRELLIS2 is the cheap half; the image generator (FLUX) was the VRAM bottleneck.
- **Numbers that still matter:**
  - FLUX schnell fp8, 1024x1024, 4 steps: 41 s, peak 11,354 MiB (about 9,773 MiB attributable). The card has 12,227 MiB.
  - TRELLIS2 Q8_0 (8-bit quantised), `1024_cascade`, 12/12/12 steps: 309 s, peak 4,384 MiB (about 2,970 MiB attributable).
  - Run them sequentially, calling `POST /free {"unload_models": true, "free_memory": true}` between.
  - Output: 500,258 faces, 359,235 vertices, 20.5 MB `.glb`, 2048x2048 base-colour and metallic-roughness textures. Blender import scale factor to 1.8 m was 1.797.
  - Face budgets (25,000 faces is indistinguishable from 500,000 at 640x480): hero or entity 25,000 faces / 1024 texture; mid-ground 10,000 / 512; background 3,000 / 256-512. Decimating afterwards floors at about 10,947 faces and wrecks the UV layout.
  - Install: Python 3.11.9, torch 2.8.0+cu128 (sm_120 needed for the RTX 5070 Ti Laptop), ComfyUI on port 8189, in a separate environment from the pipeline's ComfyUI.
- **Rejected / failed:**
  - Two-view workflow (`Trellis2Multiviews_GGUF.json`): independently generated views disagree and the mesh melts. Use one image.
  - Decimating the finished mesh: blotchy texture. Set `target_face_num` at generation.
  - A prompt asking for "featureless matte skin" gave a flat grey texture (mean 148/146/149). Texture quality comes from the reference prompt; add mottling or staining, never dramatic lighting.
  - Five install defects had to be worked around: the installer picks Linux wheels on Windows; three wheels have malformed `.dist-info` names that break pip; `rembg` lacks an ONNX backend; `triton-windows` resolves to the wrong major version; the `ComfyUI-GGUF` node pack is required but undocumented (symptom: a tensor shape error, 1536 vs 1632, mid-generation).
- **Led to:** `orchestrator/adapters/comfyui/trellis_runner.py`, `trellis_workflow.py` and `trellis_nodes.lock.json` (all still exist); `orchestrator/adapters/assets/gltf.py`; the prop-generation contract in `orchestrator/adapters/PROP_GENERATION_CONTRACT.md`. The bundled `finding_degrade_fps.md` is unrelated: `DegradeResult.output_fps` echoes the request rather than the probe. As of this check, `orchestrator/adapters/postprofile/runner.py` line 690 still reads `output_fps=request.profile.output_fps`, so that finding appears unfixed (the frame count is verified, but probed fps and dimensions are not compared).
- **Status:** Historical for the FLUX stage (FLUX removed December 2026; VRAM figures for FLUX no longer apply). The TRELLIS2 numbers and install lessons are current.
- **Full report:** `git show 228533a:spikes/16_trellis_assets/FINDINGS.md`; `git show 228533a:spikes/16_trellis_assets/TRELLIS_INSTALL_NOTES.md`; `git show 228533a:spikes/16_trellis_assets/finding_degrade_fps.md`

## 17 — Asset round trip into a delivered shot
- **Question:** Does a registered generated asset (the spike 16 entity) survive the whole pipeline: registration (FR-03), persisted scene, real Blender master render, and CCTV degradation into a delivered clip?
- **Verdict:** Yes, through the real CLI, job queue and lease path, with no direct record patching. Functional integration only: it is not Phase 1 acceptance or resource acceptance.
- **Numbers that still matter:**
  - Full 15 s run: build-scene 2.078 s; render-master (including assembly) 1047.172 s; degrade-media 186.859 s.
  - Master: 1280x960, 60 fps, 900 frames. Delivery: H.264, 352x288, SAR (sample aspect ratio) 12:11, 10 fps, 150 frames, 15.000 s, 156,739 bytes.
  - Figure bounds in Blender: 0.5 x 0.35 x 1.8 m.
  - Default watchdog failed at 91 of 900 frames: with 900 frames and the default normalised floor 0.001, only 1.111 s per single-frame update is allowed, but the first-visible-mesh interval was up to 2.233 s. Diagnostic rerun used floor 0.0002487528445856717 (= 1 / (900 x 2 x 2.2334)) and a 3600 s wall clock.
  - Test suite at the time: 1575 passed, 36 skipped.
- **Rejected / failed:**
  - Default watchdog budget for this render: it misclassified a slow-but-progressing render as "VRAM thrash suspected". Not evidence of real thrashing.
  - First probe crashed before Blender: `ObjectSpec` allowed `material=None` but a shared validator called `.strip()` on it. Fixed by splitting the name and material validators (no fake override added).
  - The harness's optional master-sample export decoded the large FFV1 master per sample and was stopped; delivery-only sampling replaced it.
- **Led to:** the `ObjectSpec` validation fix in `orchestrator/adapters/blender/scene.py`; `tests/service/test_asset_render_roundtrip.py`; the pattern of an explicit, recorded local throughput floor for long renders. Imported figures omit a material override to keep their own texture.
- **Status:** Historical. The watchdog floor was a provisional diagnostic value, not a production setting. Visual review noted the figure moved by rigid translation (no walking animation) and was low-contrast in shadow.
- **Full report:** `git show 228533a:spikes/17_asset_roundtrip/FINDINGS.md`; `git show 228533a:spikes/17_asset_roundtrip/CONTRACT.md`

## 18 — Asset sourcing from Poly Haven and Sketchfab
- **Question:** Can the pipeline search for and acquire third-party models, textures and HDRIs (high-dynamic-range environment images) with safe, licence-checked, hash-verified registration?
- **Verdict:** Yes. Real searches and acquisition of four assets succeeded through the CLI. Only CC0 and CC-BY content is accepted, with a fresh licence check before download. This is acquisition only, not scene authoring.
- **Numbers that still matter:**
  - Live run acquired `ph_wooden_table_02` (model, CC0-1.0), `ph_brown_planks_03` (texture, CC0-1.0), `ph_studio_small_09` (HDRI, CC0-1.0) and `sf_selected_model` (Sketchfab model, CC-BY-4.0). One Sketchfab download was about 35 KB.
  - Both downloaded GLBs imported in Blender 5.2.0 (factory startup, autoexec disabled): the Poly Haven table had 1 mesh and 3 image links; the Sketchfab model had 1 mesh and 0 image links (untextured source).
  - Tests: 103 focused passed; full suite 1651 passed, 40 skipped; later 1669 passed, 40 skipped (496.86 s).
  - Credentials are read at runtime only, from the configured token file path; never logged.
- **Rejected / failed:**
  - Routing downloads through BlenderMCP (another checkout compared statically): it skips licence enforcement, size caps, hashing and the project registry. Its Blender-side ideas were borrowed; its downloader was not.
  - First live run's smoke verifier rejected a benign manifest field: a verifier bug, not a provider failure.
- **Led to:** `orchestrator/adapters/assets/` (`providers.py`, `http.py`, `gltf.py`, `models.py`, `CONTRACT.md`) and `orchestrator/service/sourcing.py`; the `acquire_asset` operation and `asset_preview` endpoint in `orchestrator/api/`. The BlenderMCP comparison set the follow-up order that spike 19 and 20 implemented: PBR (physically based rendering) material bundles, then thumbnails, then bounds feedback and optional fit mode, then HDRI. Source reuse is covered by `THIRD_PARTY_NOTICES.md` (MIT notice).
- **Status:** Superseded in scope by spikes 19 and 20 (which built the follow-ups); the acquisition adapter itself is current.
- **Full report:** `git show 228533a:spikes/18_asset_sourcing/FINDINGS.md`; `git show 228533a:spikes/18_asset_sourcing/BLENDERMCP_COMPARISON.md`

## 19 — PBR materials from registered assets
- **Question:** Can registered texture maps be bound to named room materials through the existing Location API/CLI, and survive build, persist, reopen and Blender render?
- **Verdict:** Yes. Implemented as typed `PBRTextureSet` on `Location.material_overrides`; structural proof only (shader graph, packing, reopen), with no claim of visual-quality gain.
- **Numbers that still matter:**
  - Roles: `base_color` (required), `normal_gl`, `roughness`, `metallic`, `arm` (ambient occlusion / roughness / metallic packed). `uv_scale` > 0; `normal_strength` >= 0 (verified at about 0.65); `ao_strength` 0 to 1, default 0.
  - Base colour is sRGB; every other role is Non-Color. Dedicated roughness/metallic maps override ARM channels. No displacement, alpha or DirectX-normal support.
  - Texture inputs must be type `texture` and PNG/JPEG/WebP, fully decoded under configured byte and dimension caps (a JPEG missing its two-byte end marker passes `Image.verify()` but fails `Image.load()`).
  - `material_overrides` is rebuild-triggering: approved dependent shots become stale; artifacts are kept.
  - Static plan hash unchanged: `92de3ed3...b03788a` (full value in the report). Full suite: 1669 passed, 40 skipped, 496.86 s.
- **Rejected / failed:**
  - Guessing map roles from filenames: roles are explicit.
  - Importing the other project's downloader: only shader-node and packed-channel ideas were adapted.
  - A process violation (an agent patched the primary checkout directly) was reverted and recorded.
- **Led to:** `PBRTextureSet` and `Location.material_overrides` in `orchestrator/domain/entities.py`; `orchestrator/adapters/blender/scene.py` (`MaterialSpec.textures`) and `worker.py`; `ProjectStore.verify_asset(..., usage='texture')`. `PBRTextureSet`/`material_overrides` still appear in `orchestrator/` and its MCP resource docs.
- **Status:** Current as a feature. Workbench previews remain flat-material (cannot show PBR).
- **Full report:** `git show 228533a:spikes/19_pbr_materials/FINDINGS.md`; `git show 228533a:spikes/19_pbr_materials/CONTRACT.md`

## 20 — Overnight production follow-through
- **Question:** Can the remaining authoring gaps be closed in one pass: discovery with previews, opt-in fit, HDRI lighting, Script-driven scene authoring and publication credits, ending in a dressed, delivered 15 s shot?
- **Verdict:** Yes, all five implemented and a full dressed shot rendered and delivered. Creator visual acceptance and publication rights stayed pending: the room still looked synthetic and the figure low-contrast.
- **Numbers that still matter:**
  - Discovery: Poly Haven taxonomy 296 categories; Sketchfab 18. Previews: Sketchfab 448x252 JPEG (9,198 bytes); Poly Haven 256x201 WebP (8,842 bytes).
  - Dressed shot: 900 frames, 1280x960, 60 fps, FFV1 master. Render 464.344 s, assembly 170.797 s, total job 635.141 s. Delivered 15.000 s, 150 frames, 10 fps, 352x288, SAR 12:11.
  - HDRI check: strength 1.75, rotation about 0.731 rad, Non-Color input, packed image survives reopen.
  - Credit card test: 352x288, 10 fps, 50 frames (5 s).
  - Reused spike 17's throughput floor 0.0002487528445856717 and 3600 s wall clock; production defaults unchanged.
  - Final suite: 1744 passed, 50 skipped, 517.12 s.
- **Rejected / failed:**
  - Objects placed with centre at z=0 were half-buried (caught in review); fixed to table centre z=0.26, chair 0.375.
  - Review camera profile inherited 640x480/12 fps, which the low-light PostProfile (352x288/10 fps) rejected; repaired with a post-only profile revision, with no re-render.
  - Default exact-axis fit stays; uniform "contain" fit is opt-in.
  - First full suite had 5 test-fixture failures (selector and fixture issues, assertions kept); superseded by the clean run.
- **Led to:** `EnvironmentBinding` (`orchestrator/domain/entities.py`, `adapters/blender/scene.py`); Script-driven authoring via `derive_script_scene_plan` in `orchestrator/api/` and `orchestrator/service/script_authoring.py`; credit cards in `orchestrator/service/credits.py`; the `asset_preview` endpoint. All confirmed still present. Credit cards display CC-BY attribution; unknown or internal rights remain publication blockers.
- **Status:** Current as features; the render numbers are historical diagnostics.
- **Full report:** `git show 228533a:spikes/20_overnight_production/FINDINGS.md`; `git show 228533a:spikes/20_overnight_production/CONTRACT.md`

## 22 — MiniMax H3 (joint video and audio generator) local workflows
- **Question:** Can MiniMax H3 (a model that generates video and audio together) take the clean Blender master as a reference and produce a usable audiovisual candidate on this 12 GB GPU machine, locally?
- **Verdict:** Yes, with care. After several failed or quiet runs, the creator accepted the test as successful on 2026-11-12 (8 s, 384x288 candidate via the ComfyUI "H3 Easy" route), and on 2026-11-13 the first-person prompt test as passing. Accepted as a feasibility test only: not production approval, publication clearance or default-backend promotion.
- **Numbers that still matter:**
  - Local runtime: ComfyUI v0.44.0, Torch 2.11.0+cu130, Python 3.11.9, H3 Easy plugin (nkxx188), four checkpoints totalling 30,766,905,991 bytes (NVFP4/INT8 variants; file sizes are not VRAM requirements). Models are listed in `LOCAL_MODEL_CATALOG.json`.
  - Native clock: 24 fps, 32 kHz stereo audio, 768p. The 60 fps master must be converted to 24 fps before loading.
  - 640x480 run failed: stopped at the 2 GiB available-RAM floor after 1 of 20 sampler steps (729 s). Minimum available RAM 1.868 GiB; GPU peak 11,743.645 MiB (whole device including other processes).
  - Staged 384x288 run (8 s, 192 frames, res_multistep, 20 steps, denoise 1): succeeded; 1080.8 s total. Staging (unload text encoder and VAE before diffusion) dropped worker private memory from 15.037 to 4.797 GiB.
  - Audio: native output was about -41.7 LUFS, first 7 s near -75 dBFS (silent). Known-audio VAE round trip was clean (-24.375 to -24.940 dBFS), so the audio VAE was not the cause. Creator's exact prompt (explicitly demanding audible hiss and creaks) raised first-7 s RMS from -69.1175 to -48.6627 dBFS (+20.45 dB); run took 572.865 s.
  - Safety policy: 6 GiB RAM admission, stop after 3 samples under 2 GiB, 180 s (later 600 s) startup, 1800 s execution.
  - Hosted API pricing (researched): $0.08 per second of input and output at 768P; 8 s plus 8 s is $1.28.
  - Licence: H3 Community License excludes US, EU, UK and South Korea, including outputs; territory had to be confirmed by the creator.
  - Camera finding (2026-11-13): naming a subject to keep from `<Video 1>` makes H3 copy the reference's camera. A static CCTV reference gave a fixed corner camera whatever the prompt said. 756.8 s native execution for the passing Stage J candidate.
- **Rejected / failed:**
  - Hosted-first plan: replaced by local-only after the creator's clarification.
  - ComfyUI 0.21.1 (the existing install): too old for H3 graphs (need 0.30+).
  - Two-view or multiframe guides as exact preservation: no model path guarantees preserved camera, timing or voice.
  - Lowering the 2 GiB safety floor to pass: refused.
  - Quantisation as the cause of silent audio: not supported by the VAE round trip.
- **Led to:** `orchestrator/adapters/minimax_h3/` (`core.py`, `local_h3.py`, `direct_comfy.py`, `native.py`, `runner.py`, `schema.py`, `h3_staging/`, model catalog JSONs, `H3_PROMOTION_CONTRACT.md`, `H3_PROMPT_FINDINGS.md`) and `orchestrator/service/minimax_h3.py`. It is an opt-in adapter, disabled until `[minimax_h3]` is configured. The shared owned-process-tree supervision was later reused by spike 23.
- **Status:** Current (the adapter is in `orchestrator/`); the individual run timings are historical.
- **Full report:** `git show 228533a:spikes/22_minimax_h3_workflows/<file>` for each of: `LOCAL_FINDINGS.md`, `LOCAL_CONTRACT.md`, `LOCAL_INFERENCE_CONTRACT.md`, `RESEARCH.md`, `EASY_REVIEW.md`, `TEST_CONTRACT.md`, `TEST_FINDINGS.md`, `DIRECT_COMFY_CONTRACT.md`, `DOWNLOAD_FINISH_CONTRACT.md`, `CREATOR_PROMPT_RUN.md`, `CREATOR_SUCCESSFUL_PROMPT.md`, `C_DRIVE_AUDIT.md`.

## 23 — Joint audio-video analyzer (Qwen Omni)
- **Question:** Can a local Qwen2.5-Omni model listen to and watch reference or generated footage, so Claude and Codex (which cannot listen) can understand the creator's intent and review generated sound?
- **Verdict:** Yes, it runs reliably within the memory limits, up to 25 s clips. Its captions are provisional and advisory: it gave optimistic feedback on near-silent audio and sometimes contradicted the creator's annotations, so semantic accuracy is not certified.
- **Numbers that still matter:**
  - Model: Qwen2.5-Omni-7B, Thinker only, revision `ae9e1690543ffd5c0221dc27f79834d0294cba00` (Apache-2.0), NF4 (4-bit) language linears with BF16 audio and vision encoders (196 quantised and 420 unquantised linears). Four shards, 19,937,539,032 bytes. Environment: Torch 2.11.0+cu130, Transformers 5.22.2, bitsandbytes 0.50.2, PyAV 17.0.0.
  - Input: 16 kHz mono audio plus frames at 0.8 fps (1.25 s spacing); frames `max(4, 2*ceil(duration*0.4))`.
  - Fit (supervised): 10 s: 8 frames, 86 tokens, 216.8 s total, GPU peak 10,668 MiB; 15 s: 12 frames, 63 tokens, 106.1 s, 10,888 MiB; 25 s: 20 frames, 83 tokens, 128.4 s, 11,728 MiB (only 217 MiB GPU free at tightest). Minimum sampled available RAM 6.5 to 6.6 GiB. All telemetry is whole-device and not a minimum requirement.
  - Final defaults: 25 s windows, 2 s minimum overlap, 500 token cap, default clip 8 s, maximum 25 s. Generated-audio review requires an intent brief.
  - Guards: 6 GiB available RAM, 8 GiB free GPU, 8 GiB disk; 900 s deadline; stop after 3 samples under 2 GiB.
  - Final tests: 89 adapter tests and full suite 1833 passed (50 skipped); 121 native CPU/supervision checks passed.
- **Rejected / failed:**
  - First model load failed with Windows error 1455 (paging-file/commit exhaustion). Fix: disable Transformers' `caching_allocator_warmup` only during `from_pretrained`, restored in `finally`.
  - A Windows exit race (memory sampling denied during process exit) falsely failed a good run; the helper now accepts fresh proof that the original identity is gone.
  - Longer or more detailed prompts and annotation-guided prompts: more text, not proven better; they added unsupported claims and omitted requested uncertainty sections.
  - TorchCodec embedded-audio helper: replaced by explicit PyAV decoding to avoid shared FFmpeg DLLs.
- **Led to:** `orchestrator/adapters/qwen/` (`analyze.py`, `core.py`, `job.py`, `runner.py`, CLI `python -m orchestrator.adapters.qwen analyze|review|inspect`) and the queued production GPU job `qwen_audio_review` (`orchestrator/api/AUDIO_REVIEW_CONTRACT.md`); also `orchestrator/service/audio_review.py`. Runtime located via `[qwen_review].runtime_dir`.
- **Status:** Current (adapter in `orchestrator/`). The spike's reference clip (a Mandela Catalogue video) was research material only.
- **Full report:** `git show 228533a:spikes/23_joint_av_analyzer/<file>` for each of: `FINDINGS.md`, `CONTRACT.md`, `CREATOR_INTENT_AND_REVIEW.md`, `LONGER_CLIP_FIT.md`, `RECOVERY_REVIEW.md`, `PROMPT_COMPARISON.md`, `DETAIL_500_TOKEN_RUN.md`, `DETAILED_25S_CONTEXT.md`, `ANNOTATION_PROBE.md`.

## 24 — FilmCraft as the editing front end
- **Question:** Can the orchestrator drive FilmCraft (an open-source Rust video editor, "NLE" = non-linear editor) programmatically, and what does it cost on the GPU?
- **Verdict:** Yes on both. Two independent control routes exist and GPU cost is negligible, so the spike recommended "integrate, do not fork yet". The operator then chose Route B (a docked Assistant panel inside FilmCraft's own UI code), and a first-milestone panel shell was built and verified on a branch in a local clone.
- **Numbers that still matter:**
  - Headless `filmcraft-cli` (more than 650 engine commands) and a live JSON-lines TCP control channel (`filmcraft --control <port>`, `--bridge`). A 64-hex-character token authenticates every request; it must never go on a command line, in a file or in a log.
  - VRAM (video memory): idle +72 to +88 MiB; full-resolution playback +90 MiB; half-resolution playback is noise. 192 of 192 frames shown, 0 dropped, hardware decode.
  - Desktop apps (Discord, Spotify, etc.) already held 2,094–2,119 MiB of the discrete GPU before FilmCraft started. MiniMax H3 at 640×480 peaks at 11,372 MiB on a 12,227 MiB card, so H3 would already have been refused.
  - Build: clean release 20m 02s; incremental 15m 44s; `target/` 1.76 GB; the panel patch was 3 files plus one new 120-line file. FilmCraft 0.20.1.
- **Rejected / failed:**
  - Forking the editor now: speculative, because the operator had no editing preferences yet.
  - A custom front end on their engine (Route C): too large.
  - Never measured: playback during H3 generation, export load, and long multi-track timelines.
  - `ui.set` reports ok for settings it ignores, so every setting needs a readback.
- **Led to:** Removed. FilmCraft was dropped in December 2026. The only residue is a mention in `orchestrator/api/MCP_CONTRACT.md` (line ~203). The pre-flight idea ("name the processes holding the GPU") is a generic lesson, not FilmCraft-specific.
- **Status:** Historical (FilmCraft removed; the subject of this spike no longer exists).
- **Full report:** `git show 228533a:spikes/24_filmcraft_nle/FINDINGS.md`

## 25 — Voice conversion (Seed-VC)
- **Question:** Can Seed-VC (speech-to-speech voice conversion) carry a frightened whispered human performance into a synthetic voice convincingly?
- **Verdict:** No, for now. The creator judged the conversions "not particularly good". Part of the whisper became voiced speech. The runtime was later deleted.
- **Numbers that still matter:**
  - Source: the creator's 27.2 s whisper, −44.0 dBFS RMS, voiced share 0.47. Converted outputs were 27.19 s, voiced share 0.54 (male) and 0.62 (female).
  - RTF (real-time factor, processing time over audio duration) 0.34 male, 0.26 female. The first run took 188 s including model download; the second took 32 s.
  - torch 2.8.0+cu128 was needed for the RTX 5070 Ti (sm_120); the repo's pinned torch 2.4.0 does not support it. Seed-VC commit `51383ef`.
  - Licences: Seed-VC code and weights GPL-3.0 (run as a separate process, never distributed); Chatterbox VC is MIT but retired and watermarks every output.
- **Rejected / failed:**
  - Seed-VC on a whisper: the whisper turned partly into voiced speech.
  - Chatterbox VC: retired, mandatory PerTh watermark.
  - Not tried: `--f0-condition True`, a normal-voice source, a trained voice actor as the source.
- **Led to:** Nothing in the codebase (no grep hits for Seed-VC in `orchestrator/` or skills). The 9.6 GB `_work` environment was deleted on 2026-11-20.
- **Status:** Historical (rejected by ear).
- **Full report:** `git show 228533a:spikes/25_voice_conversion/FINDINGS.md`

## 26 — Fish Audio Drama 3 (small) on a 12 GB card
- **Question:** Can Fish Audio Drama 3 run on this machine, and does it deliver frightened speech better than IndexTTS-2?
- **Verdict:** It runs, but the creator judged it "worse than IndexTTS". Two confounds remain: the reference voice was a flat Piper clip (Piper TTS has since been removed), and the heavily compressed "small" model was used. The full model was not tried.
- **Numbers that still matter:**
  - Full model: 35.9B-parameter mixture-of-experts, 38.7 GB, does not fit in 12 GB at any quantisation (smallest GGUF 15.9 GiB). Drama3-small: 9.74 GiB.
  - Runtime: audio.cpp v0.9.5 with the `windows-x64-cuda13.3` build (the CUDA 12.4 build does not support sm_120). About 1.85× real time after a 30–50 s load per CLI call.
  - `top_k=30` (the model card's advice) stalls: 12.5 s of silence after speech. The runtime default (4097) avoided it.
  - Licence: Fish Audio Community License v1.0; commercial use only under USD 500,000 annual revenue; no hosted service.
  - PowerShell 5.1 treats the first stderr line from `audiocpp_cli` as an error under `$ErrorActionPreference = "Stop"`.
- **Rejected / failed:** Drama3-small voice quality (worse than IndexTTS-2). The full 38.7 GB model (does not fit).
- **Led to:** The audio.cpp runtime was reused by spike 27, then the model was deleted (2026-11-20). No Drama 3 code in `orchestrator/`.
- **Status:** Historical (rejected by ear). The PowerShell stderr pitfall is still true of any worker run from PowerShell 5.1.
- **Full report:** `git show 228533a:spikes/26_drama3_small/FINDINGS.md`

## 27 — Ming-3.0-tts as voice designer
- **Question:** Does Ming-3.0-tts-0.5B perform fear convincingly, and can its designed voices replace the flat Piper references that earlier tests cloned?
- **Verdict:** Ming is useful as a voice designer, not as the performer. Its designed voices, used as IndexTTS-2 speaker references, improved IndexTTS-2's results.
- **Numbers that still matter:**
  - Model: MIT licence; GGUF 2.86 GiB, pinned to revision `2eb8d37`. About 7–8 s per take on the RTX 5070 Ti including load.
  - Designed voice, calm: 11.2 s, median F0 (fundamental pitch) 112 Hz. The same voice directed to whisper in terror: 9.2 s, −27.6 dBFS, voiced share 0.40, 91 Hz.
  - The combination the creator called "more realistic": whisper-voice speaker, the creator's own whisper as emotion reference (strength 1.0), broken phrasing. It ran 14.7 s versus 9.1 s with no emotion reference.
  - Ming's own limits: no gasp, whisper or sob tag; emotion is weak when the words carry no emotion; its benchmark has no fear category.
  - PowerShell 5.1 garbles non-ASCII literals in BOM-less scripts. The Chinese emotion label for fear (恐惧) must be built from code points, as proven by byte-identical outputs from a garbled label.
- **Rejected / failed:** Ming as the performer: freeform and `emotion=恐惧` takes did not sound convincingly scared. Even the best combination was not heard as scary until degraded (spike 29).
- **Led to:** The recipe feeds spike 29. `orchestrator/adapters/tts/CONTRACT.md` covers reference-emotion mode and synthetic voice assets (Ming is MIT, so `reuse_scope` is `project`). No Ming runtime code is in `orchestrator/` (not confirmed beyond contract text).
- **Status:** Current as the voice-design recipe; the runtime lives outside git.
- **Full report:** `git show 228533a:spikes/27_ming3_tts/FINDINGS.md`

## 28 — Emotion references for IndexTTS-2
- **Question:** Where can emotion-reference performances come from (the creator's own voice, the CREMA-D actor dataset, synthetic), and do they work?
- **Verdict:** It depends on the emotion. CREMA-D fear works for the loud panic line. It fails for quiet hiding, because its fear is shouted and pulled the whisper out. CREMA-D sadness (crying) does not work. For quiet fear, the creator's own whisper is the only working source, because CREMA-D contains no whispering.
- **Numbers that still matter:**
  - CREMA-D: 91 actors, 6 emotions, 4 intensity levels, ODbL 1.0 / DbCL 1.0 (usable with attribution). Expresso (CC BY-NC 4.0) and RAVDESS (CC BY-NC-SA 4.0) are non-commercial only. HF mirrors mislabel licences; the originals govern.
  - Chosen references (~13–14 s each): fear male actor 1036, fear female 1029, sad male 1059, sad female 1028.
  - CREMA-D fear on the hiding line: +9 dB louder, about 2.7× the pitch (281 Hz versus 103 Hz with the creator's whisper).
  - Panic with CREMA-D male fear: 9.4 s, −15.5 dBFS, 286 Hz.
  - A fourth consent value, `licensed_recording` (CONTRACT 5.2, 2026-11-17): usable as an emotion reference only; the pipeline refuses it as a speaker.
- **Rejected / failed:** CREMA-D fear for whispered lines; CREMA-D sad for crying; the non-commercial datasets (licence). Untried next step: a hired voice actor recording a directed emotion library under a signed consent release.
- **Led to:** `licensed_recording` consent exists in `orchestrator/adapters/audiopost/`, `perfedit/` and `tts/CONTRACT.md` (which names CREMA-D, ODbL + DbCL).
- **Status:** Current (the consent value and the reference-mode finding are in the codebase). The `select_crema.py` script and clips are not.
- **Full report:** `git show 228533a:spikes/28_emotion_refs/FINDINGS.md`

## 29 — Voice degradation ("overdriven")
- **Question:** Does degrading generated voices (camera mic, phone, tape) make frightened takes believable?
- **Verdict:** Yes. The creator picked `overdriven` (2026-11-17), and the final decision was `cctv-overdriven`: the `overdriven` chain at +30 dB drive, room echo on, no dropouts.
- **Numbers that still matter:**
  - Chain: highpass 350 Hz, +24 dB (final: +30 dB) into a hard clip at 0.25, lowpass 2800 Hz, highpass 450 Hz, `aecho=0.8:0.45:28|47:0.3|0.2`, compressor 12:1, pink noise 0.035 (seed 4242), 60 Hz hum 0.02, `loudnorm` I=−18 TP=−1 LRA=11, then 8 kHz mu-law. It is deterministic: byte-identical on rerun.
  - Output is loudness-normalised to −18 LUFS (FR-08's target), so a quiet whisper ends up as loud as a panic.
  - Tested drive +12 to +36 dB. Dropouts (one 320-sample, ~14.5 ms frame muted) at 3%, 10%, 20%, 60%: all rejected.
  - Whether the final mix stays 8 kHz mu-law or goes wideband was left to the mix stage.
- **Rejected / failed:** Spike 05's profiles (`dvr-mic-2005`, `phone-call`, `tape-dub`): creator wanted more. Heavier chains (`cctv-heavy`, `cctv-wrecked`, `tape-heavy`), `crushed` and `broken-radio`. Dropouts of any rate.
- **Led to:** `orchestrator/adapters/audiopost/presets/cctv-overdriven.json` (+30 dB drive stage confirmed), plus `CONTRACT.md` and `README.md` there. This is the versioned, seeded `AudioPostProfile` (FR-32). The tuning ladder idea is still open.
- **Status:** Current (promoted into the codebase).
- **Full report:** `git show 228533a:spikes/29_voice_degradation/FINDINGS.md`

## 30 — AT-18 found-footage walkthrough
- **Question:** Can the existing Blender worker build a procedural late-Soviet-style apartment and render a six-second handheld POV walkthrough (AT-18 is the apartment acceptance scenario)? A sofa-generation pilot was added later.
- **Verdict:** The README records only how to run it and what it produces. It states a verdict about nothing, and the output is labelled diagnostic with no production acceptance. The spike became the working area for the AT-18 apartment (generated props, retained Z-Image and TRELLIS sofa runs, MatFuse cabinet). Those lessons live elsewhere, not in this README.
- **Numbers that still matter:**
  - Set: about 3.7 × 3.3 m, 2.17 m ceiling.
  - Review render: 384×288, 15 fps, 4:3, eight CPU Cycles samples, 48 kHz mono AAC; walkthrough 6 s, rough cut starts with a 1.4 s establishing insert.
- **Rejected / failed:** The README records none.
- **Led to:** The code is referenced by name from `orchestrator/adapters/PROP_GENERATION_CONTRACT.md` (`generate_trellis_sofa.py`, a MatFuse runner under `_work`). `orchestrator/api/mcp_resources/scene_realism.md` cites its `_work` handoff. `orchestrator/adapters/comfyui/CONTRACT.md` cites "spike 30" for Z-Image Base plus RealGen (lora_strength 0.6, 79 runs). Those citations break when the folder is removed. See the ambiguity notes.
- **Status:** Historical, with live citations. The tracked scripts (`run.py`, `render.py`, `generate_trellis_sofa.py`, etc.) are code, not documents.
- **Full report:** `git show 228533a:spikes/30_at18_found_footage/README.md`

## 31 — Viral horror study (breakouts versus controls)
- **Question:** What separates breakout horror videos from their channel's ordinary uploads, to inform pacing, structure and the pilot script? Pairing: a "breakout" is a channel's unusually popular upload and a "control" is an ordinary upload from the same channel.
- **Verdict:** Provisional, and it supports no universal rule. Across 8 complete pairs, Gemini logged an earlier first anomaly in 6 breakouts, a later first scare in 5, earlier in 1 and none in 2. The only hypothesis carried forward: establish what deserves attention early, then give the scene time before a threat-driven shock. The study has no audience retention data. Viewer effects are craft hypotheses, not measured.
- **Numbers that still matter:**
  - Selection: 20 pairs plus 5 unpaired debuts, 45 videos. Gemini produced usable breakdowns for 27 of them, with 223 timestamped craft notes, 8 complete pairs (C1, C3, C4, L1, L3, L4, A1, S2) and 4 of 5 debuts. C2 and L2 were unresolved.
  - Gemini free tier: 20 requests per project per model per day (retries and failures count). The run ended with 12 saved 503s and 3 daily quota stops.
  - First anomaly, breakout versus control: L1 52/165 s, C3 26/11, C1 35/6, A1 13/134, L3 25/61, C4 27/59, S2 19/105, L4 16/41.
  - First scare: C1 364/115, C3 197/11, L1 206/184, L3 none/183, A1 46/198, S2 163/154, C4 365/179, L4 none/243. Several labels are doubtful (A1's 46 s is a static transition).
  - Model validation: `gemini-3.8-flash` is unusable (5 of 7 breakdowns wrote 3:48 as 348). `gemini-4-hydrogen` matched real length in all 9. Two runs agreed on beat boundaries (median gap 0 s) and first scare (1 s); first anomaly differed by 48 s, so it is soft.
  - Title counts (breakout/control/unpaired): "VHS" 2/2/0, "found footage" 5/4/0, "analog horror" 6/4/1, "Backrooms" 5/5/1.
- **Rejected / failed:** Discovery run 1 (dominated by ads, games, Shorts). `gemini-3.8-flash` (timestamp corruption). Manual spot-check (the creator declined). Thumbnail, comment and retention analysis was never done. Three videos were never attempted.
- **Led to:** Spike 32's skills and technique cards cite it (see 32). Spike 32 `CORPUS.md` assesses its corpus. Nothing in `orchestrator/` references it by name. Its raw data lived in `_work/viral-study/`, which is not tracked.
- **Status:** Historical and provisional. The study was never completed (thumbnails and comments were still pending).
- **Full report:** `git show 228533a:spikes/31_viral_horror_study/FINDINGS.md`, `git show 228533a:spikes/31_viral_horror_study/STUDY_DESIGN.md`

## 32 — Filmmaking knowledge curation
- **Question:** Can curated filmmaking knowledge (horror direction, camera, lighting realism, sound and editing, shot review) be connected to Shotwright's tools, and does giving it to Claude improve its planning?
- **Verdict:** The curation was built: 12 technique cards (T-01 to T-12; later reports extend to T-18), an execution map, a source register with 21 attributed cards, and five Claude skills. The evaluation was mixed. In a two-session Claude planning test on 7 original briefs, one reviewer scored the arms 114/114 and the other 117 (baseline) to 115 (guided); no hard failures. The guided arm planned weaker motion previews in two cases (B01, B04), so the camera skill now calls for short uninterrupted previews. Whether the knowledge improves production quality is unproven.
- **Numbers that still matter:**
  - Planning test: `claude-sonnet-5-5`, low effort, one turn, 210 s timeout; 14.06 s baseline versus 16.82 s guided; 1,910 versus 2,261 output tokens; prompt tokens 5,352 versus 8,168.
  - Blender 5.2.0 CPU probe (B02 hallway coat): four 320×180 stills at 4 samples, 10.2 s wall time; coat height 9.80–9.91% of frame (cap 12.5%); coat orientation 0°, 0°, 32.5°, 65° at 0, 6, 8, 10 s. The coat was hard to read in the stills.
  - First public-video Gemini request was blocked by a provider location restriction.
- **Rejected / failed:** Adopting external skill defaults that prescribe constant motion or music. Not adopted: a vector database or knowledge graph (judged unnecessary for the 12 original cards; start with full-text search).
- **Led to:** The five skills in `.claude/skills/` (`shotwright-horror-direction`, `-camera-direction`, `-lighting-realism`, `-sound-editing`, `-shot-review`). Their SKILL.md files link into `spikes/32_filmmaking_knowledge/` and need relinking to `docs/filmmaking-knowledge/`. `orchestrator/api/mcp_resources/` holds related guides (`horror_direction.md`, `cinematography.md`, `sound_design.md`, `preview_review.md`).
- **Status:** Current (knowledge base kept). The evaluation of whether it helps is open.
- **Full report:** Findings and briefs: `git show 228533a:spikes/32_filmmaking_knowledge/FINDINGS.md`, `git show 228533a:spikes/32_filmmaking_knowledge/BRIEFS.md` (seven fixtures B01–B07: apartment, background anomaly, stairwell, CCTV, analog broadcast, sound-driven, cinematic). Moved documents:
  - `docs/filmmaking-knowledge/TECHNIQUES.md`: technique cards T-01 to T-18, each with intent, execution, alternatives, failure modes and checks.
  - `docs/filmmaking-knowledge/EXECUTION.md`: execution map X-01 to X-12 (authority, Blender, geometry, previews, assets, H3, audio, evaluation, FilmCraft); audit date 2026-11-27.
  - `docs/filmmaking-knowledge/PROFESSIONAL_SOURCES.md`: source register, book-access ledger, 21 attributed claim cards, video candidates.
  - `docs/filmmaking-knowledge/OPEN_SOURCE.md`: audit of external open-source filmmaking skills and tools (licence, security, adoption decisions).
  - `docs/filmmaking-knowledge/CORPUS.md`: integrity and coverage of spike 31's corpus against curriculum areas A–J.
  - `docs/filmmaking-knowledge/EVALUATION.md`: evaluation protocol, blinding, results ledger.
  - `docs/filmmaking-knowledge/HORROR_SOUND_DESIGN_REPORT.md`: horror sound design report (spotting, cue design, scene phrases) from published authors' analyses.

## 33 — Audio sources, live verification
- **Question:** Do the Freesound and Stable Audio adapters work against the real services?
- **Verdict:** Stable Audio 3 Medium works end to end (2026-12-04). Freesound live use is unverified (the OAuth login is interactive and was never run).
- **Numbers that still matter:**
  - One 5 s take: HTTP 202 on submit, 185.75 s wall, 39.0 s generation, so about 147 s startup (hashing 10.4 GB of pins plus server boot).
  - GPU: baseline 2,157 MB, peak 7,565 MB (about 5.4 GB for the model). Output `pcm_s24le`, 44.1 kHz, stereo, 5.016 s. Pins: 9,222,116,660 and 1,187,264,003 bytes.
  - A take wrote 3.5 MB.
  - Settings changed: `startup_allowance_seconds` 156 → 220; documented `required_disk_gb` 12 → 1.
  - `EmptyLatentAudio.seconds`: default 47.6, minimum 1, maximum 1000 (a UI bound, not a model limit). `max_seconds` stays 30. Lowest available host RAM: 7.47 GB. RAM, not VRAM, is the constraint.
  - Freesound: licence URLs come in three spellings; downloads 302 to a signed `cdn.freesound.org` URL; free for non-commercial use only.
- **Rejected / failed:** The 47.6 s and 90 s probe was killed by the memory-pressure reaper, so the duration ceiling is unmeasured.
- **Led to:** `orchestrator/adapters/AUDIO_SOURCES_CONTRACT.md`, `orchestrator/adapters/comfyui/STABLE_AUDIO.md` (220 s default confirmed), `orchestrator/adapters/freesound/`, and `audio_runner.py`. The contract itself says to record the results in this spike.
- **Status:** Current. Still unverified: live Freesound search or CC0 acquisition, any take over 5 s, and the RAM guard under real pressure.
- **Full report:** `git show 228533a:spikes/33_audio_sources/FINDINGS.md`
