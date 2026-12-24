# Execution interfaces and evidence

Audit date: 2026-11-27. Stable X-IDs below are link targets for craft skills. This is an execution map, not a new production API or a visual-quality certification. Source inspection and retained run reports were used; no production inference, render, installation, environment change, test suite, or benchmark was run. The only live bridge probe was Blender MCP health: **connected=false**, with the message that the addon could not be reached. Historical measurements remain scoped to their original workload.

<a id="x-01"></a>

## X-01 - Authority and production order

**Validated in current requirements:** PRD current requirements (`../../Shotwright_PRD_v1.2.md#current-requirements-and-production-plan`) and production plan (`../../PRODUCTION_PLAN.md`) require an authored Blender preview/master, required H3 audiovisual refinement for captured narrative footage, and FilmCraft as primary editor. Direct cards/graphics/inserts are permitted. Creator approves first representative look, episode H3 budget, and exact finished edit/delivery. Ordinary decisions proceed inside approved scope; escalate material look changes, lost key events, or exhausted budget.

Historical optional-H3/native-default recommendations in `FILMCRAFT_ARCHITECTURAL_AUDIT.md` are superseded. Backend assembler remains useful for diagnostics, not the replacement primary editor. Source rights, reference isolation, consent, immutable versions and contained writes apply throughout.

<a id="x-02"></a>

## X-02 - Discover and call the actual interface

**Validated by source inspection:** [routes.py](../../orchestrator/api/routes.py) is the declarative operation registry. [mcp.py](../../orchestrator/api/mcp.py) discovers `/tool-manifest` from the running authenticated loopback server and prefixes names with `pipeline_`; it is a client, not another store/job runner. [cli.py](../../orchestrator/api/cli.py) exposes the same registry with hyphenated command names. Read current schemas and tokens before mutations; do not invent a convenience operation or infer current enablement from an old run.

Use this checkout's existing `.venv/Scripts/python.exe -B -m orchestrator.api.cli ...`, with project/settings arguments appropriate to the active project. Historical README examples using `D:/Work/video_pipeline` are stale paths. No current Shotwright server manifest or settings were fetched in this audit, so configured runtime availability is unverified.

<a id="x-03"></a>

## X-03 - Blender MCP and authored Python

**Available schema; live bridge unavailable:** exposed Blender tools include `get_scene_info`, `get_object_info(object_name)`, `get_viewport_screenshot(max_size)`, `execute_blender_code(code)`, `sync_camera_to_viewport`, `export_glb`, provider search/import, and optional hosted Hunyuan/Rodin operations. Tool exposure does not establish enabled providers, network authorization, rights, or usable credentials. Do not send reference images to these generative tools.

Use MCP for incremental inspection/authoring when connected. Versioned headless Python is the pilot's repeatable render route; retain script/source hashes, Blender identity, active camera, dependencies and event markers. `execute_blender_code` is unrestricted Python capability rather than a typed production geometry validator. A screenshot observes the current viewport; it is not proof of final camera framing or a reopened render. `sync_camera_to_viewport` mutates the active camera and needs a VIEW_3D area. No bridge operation was used to generate or modify a scene during this audit.

<a id="x-04"></a>

## X-04 - Geometry and camera validation

**Implemented, narrower than full scene analysis:** [scene.py](../../orchestrator/adapters/blender/scene.py) validates camera placement against primitive/local bounds, rejects degenerate views and embedded lenses, samples visibility and handles profile-generated camera poses. Figure checks bound camera depth/projected size. These checks do not establish evaluated imported-mesh occlusion, deforming geometry visibility, safe clearance across a full trajectory, or that the intended reveal works.

**Optional manual Blender recipe, not a managed tool:** set the relevant frame, update the dependency graph, inspect evaluated world bounds, project named subject points through the actual camera, and ray-cast actual scene geometry across support footprints and visibility samples. Record object IDs, frame/time, lens/sensor/crop, probe origins, hits and clearances. Distinguish deliberate occlusion from accidental concealment; inspect event and reaction frames from the shot camera. Preserve prior objects by hiding replacements and retaining the prior bundle. Use [scene_realism.md](../../orchestrator/api/mcp_resources/scene_realism.md) and the apartment handoff (`../30_at18_found_footage/_work/z-image-handoff/HANDOFF.md`) as demonstrated procedures, not universal numeric thresholds. The apartment's 5,412 ray sweep is one historical test, not a prescribed count.

**Gap/future sketch:** typed evaluated bounds/raycast/projected-coverage queries with stable object IDs, time ranges and saved evidence; bounded camera candidate contact sheets. Prototype against owned scenes before promising automated cinematography judgment.

<a id="x-05"></a>

## X-05 - Previews, lighting and render

**Implemented:** `build_scene`, `render_preview`, `render_master` exist. `build_scene` retains a deterministic scene plan; worker materializes it. Standard preview is **640x480, Workbench, frame 1**, confirmed in `build_scene_plan`; it cannot verify practical lighting, timed action or a later reveal. Caller-provided camera keyframes are rejected in this profile-driven managed path. Current authored-scene pilot uses headless Blender and external master registration instead.

**Recorded craft evidence:** [low-key findings](../SPIKE_FINDINGS.md#09--low-key-living-room) and scene realism describe trapped lights, shade obstruction, room-specific practical-light adjustment and reopened renders. Warm 3000 K and brightness multipliers there are choices from one set. They are not mandatory horror lighting. Inspect emission/shadow relationships and subject/background separation in the intended display conditions.

**Optional manual recipe:** render small lit stills at setup/cue/reveal/reaction and a low-cost motion proxy before final master. Save and reopen source before final evidence. Detect engine identifiers by assignment/readback (`BLENDER_EEVEE` recorded on this machine); explicitly pin GPU devices for Cycles. **Gap:** no managed selectable lit/event preview operation was found. Future preview requests should bind scene revision, named camera, times and render settings.

<a id="x-06"></a>

## X-06 - Assets, Z-Image, TRELLIS and MatFuse

**Managed capabilities:** `search_assets`, `acquire_asset`, `create_asset`, and `generate_media`. [ComfyUI profiles](../../orchestrator/adapters/comfyui/profiles.py) define default `z_image_realgen` (Z-Image Base INT8, RealGen V2 strength 0.6, 25 steps); plain Z-Image and FLUX.2 klein 4B are alternatives. These are current code settings, not a guarantee of current GPU admission. Respect immutable ComfyUI environment and live `/object_info` schemas.

**Recorded native evidence:** [provider findings](../SPIKE_FINDINGS.md#18--asset-sourcing-from-poly-haven-and-sketchfab) acquired registered Poly Haven/Sketchfab assets with rights/hashes; [PBR findings](../SPIKE_FINDINGS.md#19--pbr-materials-from-registered-assets) verified shader links, packed images and reopen/import. This is structural proof, not rendered aesthetic acceptance. [TRELLIS findings](../SPIKE_FINDINGS.md#16--trellis2-as-a-3d-asset-source) demonstrate isolated single-image reconstruction to textured GLB and Blender import; it is a spike/authoring route, not a managed TRELLIS production operation. Its measured resource table is workload-specific. Quantized-weight provenance/licensing needs its own evidence rather than inheriting upstream rights by assumption.

**Recorded manual pipeline:** apartment handoff uses generated isolated prop photographs, TRELLIS meshes, turntables, measured front yaw, whole-footprint support rays, and selective MatFuse normal/roughness. MatFuse uses its isolated interpreter; text prompts sometimes returned the wrong material. Reopened packing/render success does not prove each subtle map improved the image. Compare matched renders, reject wrong form early, and measure dimensions/UV orientation. Do not copy old install/patch scripts into a production workflow. **Gap:** no managed MatFuse operation or general brief-to-complete-set service was found.

<a id="x-07"></a>

## X-07 - Register the authored master

**Implemented:** `pipeline_register_external_master` / `register-external-master` takes historical `shot_version`, project-relative video/source `.blend`, lowercase SHA-256 values, `blender_version`, `rights_basis`, and `expected_version`. Here the token is the **output ledger token**, zero if empty; get the unfiltered outputs before choosing it. [Master import service](../../orchestrator/service/master_import.py) probes and retains media/source copies and appends MASTER without changing Shot lifecycle/approvals. This is not proof that arbitrary external scene dependencies are portable: separately verify reopen and bound assets.

Use returned receipt `output.relative_path` for H3. Retain source camera/events, render settings, rights and hashes. No external registration was executed in this audit.

<a id="x-08"></a>

## X-08 - Required H3, bounded execution

**Implemented and required by design; enablement unverified here:** read [README](../../orchestrator/adapters/minimax_h3/README.md), [contract](../../orchestrator/adapters/minimax_h3/CONTRACT.md), [core schema](../../orchestrator/adapters/minimax_h3/core.py), and [creator prompt run](../../orchestrator/adapters/minimax_h3/CREATOR_PROMPT_RUN.md). `generate_h3_candidate`, list/cancel/inspect and explicit `promote_h3_candidate` are registered. Input is video plus exact UTF-8-decoded prompt only; source must hash-match MASTER/DEGRADED receipt for requested historical version. H3 `expected_version` is the current **Shot token**, distinct from external registration's output token and historical `shot_version`.

Pilot baseline: 8 s, 384x288, 24 fps, 20 steps. Other recorded baseline tuples in `_BASELINE_SHAPES` are 8 s 352x288 and 16.5 s 352x288, both 24 fps/20 steps. Other shapes require `experimental=true`; this never relaxes schema, frame grid, admission or budget guards. Example reservations in README are policy examples, not measured minima. Require enabled settings and positive operator VRAM/RAM/disk reservations/throughput floor, shared GPU ownership and approved budget. No automatic retries, downloads or pinned-runtime changes. `inspect-h3` is model-free; CLI owns cleanup and rejects `--no-wait`.

**Recorded evidence:** creator accepted the exact eight-second Easy-route feasibility candidate; that did not create production approval or validate the later wrapper. README retains pending-native-wrapper language, while other retained records describe later staged/native work; do not generalize acceptance across paths or infer current wrapper readiness from feasibility alone. No native wrapper run was revalidated here. Outputs remain immutable unapproved AV/WAV candidates with provenance. Promotion needs matching review, exact version and permitted approver; inspect event timing, geometry, camera and generated sound before selection.

<a id="x-09"></a>

## X-09 - Audio and voice execution

**Implemented:** `generate_piper_speech`, `generate_indextts2_speech`, `apply_performance_edit`, audio post operations and `generate_episode_sound` appear in routes; consult [TTS](../../orchestrator/adapters/tts/README.md), [PerformanceEdit](../../orchestrator/adapters/perfedit/README.md), [audio post](../../orchestrator/adapters/audiopost/README.md) and [episode sound service](../../orchestrator/service/episode_sound.py). Piper CPU and consent-bound IndexTTS GPU synthesis create takes. IndexTTS has no deterministic seed. Rights and voice identity consent are separate; catalogued restricted Piper voices block publication even when usable internally.

PerformanceEdit widens existing pauses, adds procedural breaths and segment gain without regenerating speech; it cannot invent a missing pause or shorten one. AudioPost follows it; intentional recording damage is style-specific. TTS README's historical sentence saying performance/post are not built is superseded by their implementations. H3 emits generated sound, not reused source audio: import its extracted WAV aligned to selected picture, then edit separate tracks in FilmCraft. Audio-only revision must retain selected picture identity and use zero extra H3 calls.

<a id="x-10"></a>

## X-10 - Evaluation interfaces, separate from execution

**Implemented:** `inspect_output`, `contact_sheet`, `measure_output`, `measure_asset`, `rubric_sample`, `evaluate_rubric`, `record_review` and advisory `review_audio`/`get_audio_review`. Verify hashes and measure timing/audio before interpreting. A contact sheet can miss motion; review normal playback around cues and boundaries. Historical CCTV rubric is style-specific under current PRD, not a universal cinematic pass/fail test.

[Qwen README](../../orchestrator/adapters/qwen/README.md) and creator-intent policy (`orchestrator/adapters/qwen/CREATOR_INTENT_AND_REVIEW.md`) distinguish standalone `analyze` and intent-required `review`. Model-free `inspect`; dry-run plans/probes without inference. Default windows 25 s, minimum overlap 2 s, 500 output tokens; retain raw responses, timestamps, brief, measured signal metrics, EOS/cap and partial/error flags. Shared GPU slot, no automatic retry. Its recorded operational validation does not validate semantic accuracy. Creator-prompt Qwen run even echoed visual language during audio-only review. Do not let model claims approve a take or overrule creator intent.

<a id="x-11"></a>

## X-11 - FilmCraft and final delivery

**Recorded native editor evidence:** [FilmCraft findings](../SPIKE_FINDINGS.md#24--filmcraft-as-the-editing-front-end) demonstrate headless CLI project construction/import, live loopback bridge, state readback and playback under the measured light workload. Current primary-editor requirement supersedes that report's older recommendation status. Discover installed CLI commands and enabled states before driving them; no FilmCraft tool namespace or live CLI schema was probed in this audit. Do not treat the old 650-command count as today's exhaustive schema.

Use import, separate aligned picture/WAV tracks, inspect bindings and source offsets, preview exact ranges, save before/after snapshots, and render the exact chosen cut. Live control token must remain in memory/inherited environment and be added per request; never log or store it. Read back settings because older `ui.set` calls sometimes accepted but ignored values. Concurrent H3/editor execution, export resource cost and heavier timelines were not proven by the spike.

**Gap:** current production plan explicitly leaves managed authored-scene rendering and final FilmCraft package automation to follow pilot evidence. Existing backend `export` validates approved managed-cut/Timeline receipts; arbitrary FilmCraft snapshots/exports do not acquire those bindings automatically. Preserve exact editor snapshot, media dependencies, source offsets, render settings, hashes, rights and creator approval for handoff; do not claim portable final integration until reopened and verified.

<a id="x-12"></a>

## X-12 - Future improvements and honest completion

Prioritize evaluated geometry queries and lit/event previews before model changes; next test explicit authored walk-stop-listen-turn against current profile motion using the same set/brief. Keep intent, execution recipe and evaluation rubric distinct. Future shot-intent records can name audience attention, concealed information, cue times, performance and invariant geometry. Bind accepted/rejected takes and creator reasons to immutable scene/take/edit identities, not free-floating scores.

All writes, including reports/temp/logs, must use [ProjectRoot](../../orchestrator/platform/containment.py); never bypass admission or broaden runtime environments to make a demonstration pass. Do not stop foreign applications. No live production-ready state, aesthetic acceptance, full suite result, package reopening or inference performance is claimed by this audit. The disconnected Blender bridge and unqueried live Shotwright/FilmCraft schemas are explicit current limits.
