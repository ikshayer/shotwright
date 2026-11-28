# Open-source filmmaking knowledge and tooling audit

Research date: 2026-11-27. This is a static discovery and adoption assessment, not an installation or a runtime certification. No external scripts, installers, models, MCP servers, paid APIs, or evaluations were executed. Decisions below are recommendations for a later reviewed integration; **nothing was adopted by writing this catalog**.

## Method and shared criteria

The nominated projects were traced to their authoritative repositories, with representative actual `SKILL.md` files and selected code/license/evidence files read where accessible. Additional discovery covered creative development, DCC authoring, sound, editorial interchange, objective QC, generative evaluation, research, and automation. Discovery-only entries are explicitly weaker than source-inspected entries. Search popularity and README confidence are not creative-quality evidence.

Every entry evaluates: author/provenance and maintenance evidence; license and dependencies; scope and overlap; technical versus creative evidence; execution/network/security exposure; Claude/Codex, local and MCP fit; and an explicit decision. Publicly readable does not mean permissively licensed. A skill's license does not license its models, assets, APIs, or dependencies. Maintenance observations describe the inspected snapshot, not future support.

Coverage codes: **A** directing; **B** cinematography; **C** found footage; **D** horror; **E** narrative/storyboards; **F** realism/light; **G** blocking/animation; **H** sound; **I** editing/pacing; **J** evaluation. A code means potential applicability, not proven expertise. None of the nominated general-purpose packs establishes specialist horror or found-footage competence.

Decision vocabulary: **Adopt directly**, **Adapt for Shotwright**, **Extract selected techniques**, **Use as reference material**, **Reject**. No whole external skill pack earns Adopt directly from static inspection alone.

Shotwright fit is judged against the agreed production plan: Blender authors physical scene/performance; H3 supplies captured narrative A/V; FilmCraft owns editable editorial work; Shotwright owns IDs, immutable receipts, rights, dependencies, and approvals. Generic alternative pipelines are not authority to replace that design. Every executable integration would need contained writes, explicit versions/seeds, the shared GPU slot, pinned dependencies, and preserved source/approval lineage. Reference analysis remains observational: permission in an external skill to upload reference media never overrides Shotwright's prohibition.

## Nominated sources: inspected findings

### AustinZ21/cinematic-skills — A B E I J

**Decision: Adapt for Shotwright** for `shot-director`; **Extract selected techniques** from `still-to-film`.

[Repository](https://github.com/AustinZ21/cinematic-skills), [actual shot skill](https://raw.githubusercontent.com/AustinZ21/cinematic-skills/main/skills/shot-director/SKILL.md), [pipeline skill](https://raw.githubusercontent.com/AustinZ21/cinematic-skills/main/skills/still-to-film/SKILL.md), [plate preparation code](https://raw.githubusercontent.com/AustinZ21/cinematic-skills/main/skills/still-to-film/scripts/prep_plate.py).

AustinZ21; MIT declarations; small history (three commits displayed), no audited immutable revision obtained. Actual paths are `skills/shot-director/` and `skills/still-to-film/`. Useful: shot purpose, bounded camera movement, blocking, start/end holds, geography, and explicit review language. HOME is an author case study, not independent evaluation. Music-led pacing, compulsory intra-frame motion, and never opening on black are house preferences that can damage horror.

Text guidance is portable to Claude/Codex without MCP. Executable pipeline requires Python scientific/image packages, Torch/Transformers, FFmpeg, Node/HyperFrames, optional Blender. Inspected plate code downloads unpinned model revisions via `from_pretrained`, chooses CUDA automatically, disables Pillow's pixel limit, and writes directly through `os.makedirs`/image save. It therefore cannot run unchanged under Shotwright's model, resource, or containment contracts. Extract deterministic timeline/contact-sheet ideas; do not import the still-parallax pipeline as narrative production.

### Benitoow/cinema-skills — A B E I J

**Decision: Adapt for Shotwright.**

[Repository](https://github.com/Benitoow/cinema-skills), [shot-list source](https://raw.githubusercontent.com/Benitoow/cinema-skills/main/skills/shot-list/SKILL.md), [cut-list source](https://github.com/Benitoow/cinema-skills/blob/main/skills/cut-list/SKILL.md), [export source](https://raw.githubusercontent.com/Benitoow/cinema-skills/main/skills/export-checklist/SKILL.md).

Benjamin Leleu; MIT; inspected frontmatter identifies version 1.0.0, but no immutable repository commit was recovered. Five real `skills/<name>/SKILL.md` directories: shot-list, scene-breakdown, color-script, cut-list, export-checklist. Markdown-only design has no declared execution dependencies and fits either agent locally without MCP. Concrete beat/coverage tables, must-get shots, estimated durations, and uncertainty labels are useful. No independent film-quality evaluations were found.

Lens ranges need sensor/format context; a generic three-must-get-shot rule is a heuristic. Export loudness/platform presets explicitly require verification and cannot become fixed Shotwright acceptance values. Adapt document fields to production IDs, exact frame timing, creator intent, and FilmCraft snapshots. Overlaps Austin's shot planning; use one local schema rather than competing routers. Text itself does not grant write/network authority.

### scenario-labs/skills — A B E F G H I J

**Decision: Extract selected techniques**; reject blanket installation.

[Repository](https://github.com/scenario-labs/skills), [release history](https://github.com/scenario-labs/skills/releases), [local Blender family](https://raw.githubusercontent.com/scenario-labs/skills/main/skills/dcc/blender/README.md), [actual router](https://raw.githubusercontent.com/scenario-labs/skills/main/skills/dcc/blender/scenario-blender-expert/SKILL.md), [quality gate](https://raw.githubusercontent.com/scenario-labs/skills/main/skills/scenario-quality-gate/SKILL.md).

Scenario Labs; MIT; active release history, including v0.62.0 at displayed short commit `94cab3f`. Inspected `main` is newer/mutable and is not claimed equivalent to that release. Two distinct systems matter: cloud Scenario skills require authenticated Scenario MCP and may spend/upload; `skills/dcc/blender/` expert skills can use local Blender without cloud service. The family requires sibling router scripts, Blender 5.2, and sometimes a live bridge. Current bridge tool names differ from this session's Blender MCP.

Reported headless/live tests and documented defects are stronger evidence than marketing, but were not reproduced here; some provenance tests are absent from distribution. Extract staged audits, contact checks, and explicit evidence gaps. Image Quality Gate is a billed Enterprise service, not local video/horror approval; its own documentation records false structural passes. Overlaps existing Blender/Qwen reviews. Any local scripts still need complete source/dependency inspection and containment adaptation.

### full-aigc-skills/blender-skills — B E F G I J

**Decision: Adapt for Shotwright** at workflow level; no executable adoption.

[Source README](https://github.com/full-aigc-skills/blender-skills/blob/main/README.md), [license](https://raw.githubusercontent.com/full-aigc-skills/blender-skills/main/LICENSE), [cinematography skill](https://raw.githubusercontent.com/full-aigc-skills/blender-skills/main/skills/blender-cinematography/SKILL.md), [recreation skill](https://raw.githubusercontent.com/full-aigc-skills/blender-skills/main/skills/blender-video-recreate/SKILL.md).

PartMe.AI / Full Stack Skills; Apache-2.0; README reports manifest 1.3.0 and 27 skills; an upstream navigation page still lists 23, illustrating stale discovery metadata. The nominated skills.sh URL was inaccessible through the browser tool, but authoritative source exists. No immutable revision obtained.

Actual `skills/blender-cinematography/SKILL.md` separates camera visibility from aesthetic approval. `blender-video-recreate` distinguishes observed motion from monocular estimates, preserves editable versions, and reports PASS/FAIL/UNVERIFIED by layer. Strong fit for observational reference notes and blocking acceptance. Commands such as `validation.camera_visibility` depend on a consuming harness, not merely installing this text. Windows foreground/provider behavior is explicitly unverified. Optional Dreamina/generation handoff introduces separate network/runtime exposure. Portable Markdown fits Claude/Codex; MCP routes require adaptation. Keep source media local and omit remote-reference handoff. Broad overlap with Scenario/RobLe3 means extract one evidence contract rather than install all three routers.

### RobLe3/cc-blender-skill — B F G J

**Decision: Extract selected techniques.**

[Repository](https://github.com/RobLe3/cc-blender-skill), [v1.4 release](https://github.com/RobLe3/cc-blender-skill/releases/tag/v1.4.0), [camera source](https://raw.githubusercontent.com/RobLe3/cc-blender-skill/main/plugin/skills/blender-cameras/SKILL.md), [integration evidence](https://raw.githubusercontent.com/RobLe3/cc-blender-skill/main/docs/test-results/v1.4.0-integration.md).

RobLe3 with credited contributors; MIT; v1.4.0 release displays `a2634b5`. Actual skills live under `plugin/skills/`, not guessed `skill/SKILL.md` (404). Repository tagline says ten skills while current README/plugin says thirty; use the pinned manifest, not search metadata. Main camera source was inspected; fetching its short-hash raw URL failed, so release-equivalence is unverified.

Dual official/legacy MCP routing and native Codex checks are documented. Reported Blender 5.1.1 recipe/export tests do not certify this machine's 5.2.0; report explicitly leaves 5.2 and native Claude matrix unverified. Camera recipe assumes full-frame sensor dimensions and subject naming; human-eye/focal-length shorthand is not a physical camera model. Arbitrary bpy execution and optional asset providers require isolation. Extract bbox framing and validation patterns after checking actual aspect/sensor fit; keep local recipes behind Shotwright lifecycle/containment. Overlaps existing authoring guidance and other Blender packs.

### anthropics/skills — E I J plus engineering support

**Decision: Extract selected techniques.**

[Repository](https://github.com/anthropics/skills), [MCP builder](https://raw.githubusercontent.com/anthropics/skills/main/skills/mcp-builder/SKILL.md), [webapp testing](https://raw.githubusercontent.com/anthropics/skills/main/skills/webapp-testing/SKILL.md), [inspected per-skill license](https://raw.githubusercontent.com/anthropics/skills/main/skills/webapp-testing/LICENSE.txt).

Anthropic; actively maintained examples, mutable main without recovered SHA. Root currently calls document skills Apache-2.0; inspected webapp-testing license confirms Apache-2.0. Verify each selected folder's license/third-party notices rather than applying historical claims about proprietary document skills or assuming uniform terms.

Actual paths include `skills/mcp-builder/` and `skills/webapp-testing/`. MCP naming/errors and verifiable evaluation design transfer well; creative/art examples do not establish filmmaking expertise. MCP builder needs SDK/runtime documentation; browser testing needs Python Playwright/browser binaries and server processes. Its instruction to execute helpers before reading their source conflicts with this static audit and should not enter a supply-chain review. Local browser work can still access networks and write screenshots. Claude-oriented tool names and paths need Codex adaptation; existing repository engineering rules govern. Consider selected reference patterns only, avoiding duplicate installed document/browser skills.

### bradautomates/claude-video (`watch` skill) — research tooling for H J, not filmmaking authority

**Decision: Install as a research tool, local engine only.** Added 2026-11-27 at the creator's request.

[Repository](https://github.com/bradautomates/claude-video), pinned commit `03ceb42f7fa2c4439aca01752118044baabffb8f`, skill version 0.3.2.

- **Author and license.** Bradley Bonanno; MIT.
- **What it does.**
  - Downloads media with yt-dlp, extracts frames with ffmpeg, and transcribes with native captions first.
  - Transcription can fall back to local WhisperX 3.8.6 or to cloud Groq or OpenAI, or it can send the whole video to Gemini.
  - The base scripts use only the Python standard library.
- **Static review, before anything was run.** We read `SKILL.md`, `hooks/`, `config.py`, `setup.py`, and the network calls in `gemini.py`, `whisper.py` and `download.py`.
  - The plugin's SessionStart hook only runs `setup.py --check`.
  - On Windows, `setup.py` will pipe the uv installer script into PowerShell if uv is missing. uv was already present here, so that path did not run.
  - The WhisperX installer installs CPU PyTorch into `~/.cache/watch/whisperx-venv`.
- **Key lookup is the main risk.** The skill looks for `GEMINI_API_KEY`, then `GROQ_API_KEY` and `OPENAI_API_KEY`, in this order: the environment, then `~/.config/watch/.env`, then the current directory's `.env`.
  - The repository `.env` defines none of those names, so the teammate keys stored there cannot be picked up.
  - In `auto` mode, any future `GEMINI_API_KEY` would upload local videos to Google. That would conflict with the rule against sending unreleased Shotwright material to the free tier.
- **Installation.**
  - Only `skills/watch/` was copied to `.claude/skills/watch/`. The plugin hooks were not installed.
  - yt-dlp 2026.11.23 was installed with `uv tool`.
  - The skill was configured with `WATCH_ENGINE=local` and `WATCH_WHISPER_BACKEND=whisperx` (small model, CPU, int8). The WhisperX install warmed up successfully.
  - Deno is not installed, so YouTube extraction may be limited.
- **Use.**
  - Transcribe public podcasts and interviews into `_work/`. Transcripts, audio and frames are third-party material: they stay out of the repository, and cards quote short passages only.
  - Do not use the skill on Shotwright previews with any engine other than `local`.

### skills.sh / vercel-labs/skills — discovery/distribution, not filmmaking authority

**Decision: Use as reference material** for discovery; **Reject** popularity-driven bulk installation.

[Authoritative CLI repository](https://github.com/vercel-labs/skills).

Vercel Labs; MIT CLI, active tests/history. The catalog is a directory of heterogeneous third-party work, not a shared license, audit, or competence guarantee. Current README requires Node 22.20+, which differs from older pack examples. Installation can fetch network content, copy/link instructions into automatic agent discovery, and update mutable sources. A lock hash detects changes; it does not certify benign instructions or tool safety. Claude/Codex targets are supported by the installer, but actual skill dependencies and host behaviors remain separate. Search/copy metadata is useful; inspect original paths, licenses, scripts, references, URLs, and hooks, pin installer plus commit, and stage outside automatic activation before considering a narrow import. No installer was run.

## Expanded discovery: creative and research skill candidates

These are **discovery assessments**, based on authoritative README/source pages listed below, not complete audits of every transitive script or claim. No immutable SHAs were recovered; pinning and full source review are outstanding for every integration. This distinction prevents discovery breadth from being misrepresented as execution assurance.

| Candidate / disciplines | Provenance, scope, evidence, and compatibility | Decision and specific boundary |
|---|---|---|
| [lostsock1/opencode-filmmaker](https://github.com/lostsock1/opencode-filmmaker) — A E H I J | Independent OpenCode suite; repository describes 13 agents and 16 skills for research, scripts, storyboard, rendering and assembly. Canonical schemas/QA potentially useful. README evidence only; license and script dependencies not independently resolved. OpenCode routing and Remotion/Manim differ from current production. | **Use as reference material.** Inspect scene schemas and handoff ideas; do not adopt its orchestrator or assume agent count proves craft quality. Network generation, shell/render execution and writes need full audit. |
| [salomonMuriel/media-production-skills](https://github.com/salomonMuriel/media-production-skills) — A E H I J | Salomón Muriel; README MIT and five real named skill families: video-director, scriptwriting, voice-direction, image-generation, sound-design. Reports live/synthetic tests but admits some adapters never run live. Remotion, Python/FFmpeg and paid providers; Claude-first, text portable. | **Extract selected techniques.** Sound intent, blind casting, loudness matching and script self-tests merit examination. Its single-review straight-through policy cannot replace creator/version gates; paid image/voice routes cannot replace local consent/runtime rules. |
| [DenisHumen/cinema-skills](https://github.com/DenisHumen/cinema-skills) — A E H I | Author's growing EN/RU library; README explicitly separates implemented scope from roadmap checkboxes. Related-project license table is discovery testimony, not verification of those projects. No full skill/dependency/license audit completed. | **Use as reference material.** Pipeline/style-bible organization useful to compare; do not count roadmap sound/color/series features as delivered or install absent license review. Broad overlap with nominated creative packs. |
| [62656456/ai-film-skills](https://github.com/62656456/ai-film-skills) — A D E H | Actual director-agent and [horror-design skill](https://raw.githubusercontent.com/62656456/ai-film-skills/main/skills/horror-design/SKILL.md) inspected; [root Apache-2.0](https://raw.githubusercontent.com/62656456/ai-film-skills/main/LICENSE) recovered. Chinese/English craft guidance separates story intent from genre presets and rejects invented color/brightness numbers. Source-ledger/negative-case references exist but were not fully audited; no measured creative efficacy established. | **Extract selected techniques.** Horror module preserves locked photography/story, asks what darkness conceals, and distinguishes prompt completion, generation, review and acceptance. Good candidate for deeper audit; no runtime/local/MCP certification. Full references, revisions, and attribution review remain pending. |
| [badgids/Story-Film-Skills sound-design](https://raw.githubusercontent.com/badgids/Story-Film-Skills/main/skills/sound-design/SKILL.md) — H J | Alan Guice; actual SKILL declares Apache-2.0 and manual invocation. Separates ambience, Foley, effects and silence; cue fields include source, perspective, duration and sync. Explicitly distinguishes native H3/LTX sound from separate post effects. Full repository license/scripts/tests not audited. | **Adapt for Shotwright** at cue-schema level after license verification. Directly relevant to door cue/reaction pilot. Do not import Stable Audio provider routing, shared project paths, or assume a declared skill flag enforces host permissions. |
| [kajisho5/sound-design-skill](https://raw.githubusercontent.com/kajisho5/sound-design-skill/main/SKILL.md) — H I J | Actual SKILL inspected; Python CLI, FFmpeg sibling and optional ACE-Step/EzAudio engines. Explicitly labels real-engine determinism/duration unmeasured and distinguishes requested beat grid from measured timing. Library rights are declared, not cleared. Source license/full implementation not resolved. | **Extract selected techniques** as design concepts: provenance handoff, immutable inputs, measured seams and honest fake-engine limits. Reject executable adoption pending license/runtime audit. Avoid importing its auto-device selection or assuming its model training-rights claim independently established; no model was downloaded. |
| [oh-ashen-one/blender-agent-skills](https://github.com/oh-ashen-one/blender-agent-skills) — F G J | Independent five-skill repository; staged builds, failure catalogs, isolated MCP, visual gating and numerical rigs. README-only; license and scripts not resolved. Local Blender/MCP plus web export; broad shell/write surface. | **Use as reference material.** Compare bounded critique/failure records; spawning instances, web export and numerical claims require independent testing and shared GPU-slot adaptation. |
| [remiehneppo/blender-skills](https://github.com/remiehneppo/blender-skills) — F G J | Local/headless skill + MCP server repository. README retains placeholder install owner and old bundled-addon assumptions; silent warning/fallback behavior is described. License/version coverage unresolved. Blender addons and server execution expand supply chain. | **Reject** as a production integration in present review. Stale setup and silent fallbacks conflict with detect/error requirements. No implication that all underlying techniques are invalid. |
| [elevenlabs/skills](https://github.com/elevenlabs/skills) — H J | Official vendor; [MIT license](https://raw.githubusercontent.com/elevenlabs/skills/main/LICENSE). Actual root families include text-to-speech, sound-effects, music, voice-isolator and dubbing. SDK/API key and network spending required; supplied evals require Cursor Agent/authentication. Their presence is not a passed local evaluation. | **Use as reference material.** Direction/parameter documentation may inform terminology. Reject as default local speech replacement; no cloning/dubbing without identity consent, no upload of references. Claude/Codex text portability does not remove cloud/API restrictions. |
| [remotion-dev/skills](https://github.com/remotion-dev/skills) — I J | Official maintained best-practice pack for React video. Current README includes markup, captions, rendering, OTIO and multimedia skills. Root `LICENSE` fetch returned 404; permission to reuse skill content remains unresolved here. Remotion runtime has separate commercial terms. | **Use as reference material.** Potential titles/editorial inserts only; does not replace FilmCraft. No copying/install until exact licensing resolved. Node/browser rendering and remote elements/fonts need separate review. |
| [KalarisLabs/research-agent-skills](https://github.com/KalarisLabs/research-agent-skills/blob/main/README.md) — research/J | Sayan Chowdhury/Kalaris Labs; README reports MIT, third-party notices and v1.2.0. Broad research, citation verification, experimental design and review skills, with CI/check tooling. Volume is not evidence of filmmaking knowledge. Full source/transitive audit not performed; text nominally portable across agents. | **Use as reference material.** Citation verification and experiment design may strengthen evidence records. Select narrow research methods only; do not install hundreds of database/network/analysis skills or treat literature summaries as measured local facts. |
| [openai/skills](https://raw.githubusercontent.com/openai/skills/main/README.md) — engineering/J | Official source now explicitly deprecated in favor of [openai/plugins](https://github.com/openai/plugins). README directs license review to each skill's LICENSE.txt. Historical curation is not current maintenance. Existing session skills already cover many artifacts/engineering needs. | **Reject** the deprecated repository as a new dependency. Use current official plugin examples as reference after their own audit; do not infer current support from old search results. No added SDK/runtime installation. |

## Expanded discovery: code, standards and evaluation foundations

These projects are not automatically-loadable filmmaking skills. They can anchor accurate local technical guidance and reproducible checks; wrappers still require ordinary implementation review. Compatibility below means architectural plausibility, not a run on Shotwright.

| Candidate / disciplines | Authority, licensing, maintenance and technical scope | Decision, local fit and limits |
|---|---|---|
| [OpenTimelineIO](https://raw.githubusercontent.com/AcademySoftwareFoundation/OpenTimelineIO/main/README.md) — I J | ASWF editorial interchange; C++ core/Python bindings/plugins; [Apache-2.0](https://raw.githubusercontent.com/AcademySoftwareFoundation/OpenTimelineIO/main/LICENSE.txt). Mature active framework by its source documentation. Stores editorial relationships and media references, not bundled media. | **Use as reference material** for frame/time semantics and interchange. Any adoption complements FilmCraft/portable receipts; cannot make an OTIO file a self-contained package. Local library works with either agent; plugin loading/file writes require review. |
| [OpenColorIO](https://raw.githubusercontent.com/AcademySoftwareFoundation/OpenColorIO/main/README.md) — F I J | ASWF color management, BSD-3-Clause code; inspected README separately marks itself CC-BY-4.0. C++/Python/configuration/LUT dependencies and CPU/GPU paths. Mature technical color infrastructure, not an automatic creative grade. | **Extract selected techniques.** Document working/display/output transforms and config identities. Prefer already supplied Blender color tooling before adding a parallel dependency. Preserve transform provenance; do not evaluate intended horror darkness by generic brightness targets. |
| [FFmpeg](https://github.com/FFmpeg/FFmpeg) — H I J | Upstream media engine; existing Shotwright tool, not a new skill. LGPL/GPL licensing depends on configured components; this audit did not inspect the local binary's build flags. Broad decode/filter/encode filesystem and protocol surface. | **Adopt directly** as an existing technical reference/tool through current wrappers, not an additional install. Generate guidance from actual supported filters/options; keep seed range clamps, contained writes and argv execution. No filter proves narrative intent. |
| [PySceneDetect](https://github.com/Breakthrough/PySceneDetect) — I J | Brandon Castellano/contributors; [BSD-3-Clause](https://raw.githubusercontent.com/Breakthrough/PySceneDetect/main/LICENSE). Python/OpenCV cut detection, editorial export, published benchmark harness. Benchmarks are evidence for boundaries, not genre or meaning. | **Extract selected techniques.** Candidate for observational shot-boundary annotation with manual correction; strobe, noise and dark analog footage need local false-positive tests. Local CPU path plausible, but not measured. Preserve source timestamps; no asset upload needed. |
| [Netflix VMAF](https://raw.githubusercontent.com/Netflix/vmaf/master/README.md) — J | Netflix; [BSD-2-Clause-Patent](https://raw.githubusercontent.com/Netflix/vmaf/master/LICENSE). libvmaf C plus Python tooling, FFmpeg integration; active model changes documented. Measures perceptual distortion relative to reference, with separate banding/other metrics. | **Extract selected techniques.** Useful encoding/regression evidence after matching scale/time/color and pinning model. Deliberate VHS grain/distortion can lower fidelity while improving the intended look: never make score maximization the horror acceptance goal. Confirm installed build support before adding dependencies. |
| [Vchitect/VBench](https://raw.githubusercontent.com/Vchitect/VBench/master/README.md) — G J | Research team includes Ziqi Huang and collaborators; CVPR research linked by repo; [Apache-2.0 code](https://raw.githubusercontent.com/Vchitect/VBench/master/LICENSE). Multiple benchmark generations share repository. Model/checkpoint/dataset terms and Torch environment are separate unresolved dependencies. | **Use as reference material.** Extract dimensions such as subject/background consistency and temporal stability into human-readable rubrics. Do not install model stack on this machine or claim benchmark scores approve causal action, frightening effect or synchronized H3 sound. GPU cost unmeasured. |
| [Microsoft Playwright](https://github.com/microsoft/playwright) — automation/J | Official browser automation framework; Apache-2.0 repository; active browser/platform testing. Requires browser binaries and JS or Python bindings; arbitrary navigation/download/screenshots can create network/write exposure. Existing session already supplies browser tools. | **Use as reference material** for future UI acceptance checks; reuse existing tools now. No need for another browser automation stack for this documentation task. Browser correctness does not assess film craft, and automation should not publish/upload without scope. |

## Ranked extraction plan

1. Adapt a single shot-intent schema from Austin/Benitoow: audience information, concealed information, blocking, camera start/end/holds, event/cut cues and exact frame intervals. Record which fields are creator direction versus observations versus estimates.
2. Add selective camera/contact/evidence checklists from full-aigc and Scenario. Implement only through existing authoring/query paths; validate geometry at event frames and extremes. Do not import a second production orchestrator.
3. Borrow sound-direction review questions and loudness-matched comparisons from the discovered sound packs after deeper source/license review. Keep performance edits on retained takes; no automatic speech regeneration or cloud migration.
4. Ground editorial/QC instructions in FilmCraft, actual FFmpeg capabilities and color/time semantics. Use VMAF/cut metrics only for their stated technical purpose. Human intent/causality and approved A/V timing remain separate checks.
5. Build an evaluation set containing conventional horror, analog graphics and found footage, including intentional stillness, darkness, noisy sound and broken camera exposure. Compare with/without selected guidance using identical briefs and resources; retain rejected as well as accepted takes. No measured benefit is asserted by this catalog.

## Evidence limitations and unresolved checks

- Browser access sometimes returned cache misses or stale directory snapshots. Failed URLs above were not interpreted as missing repositories. Direct source fixed several discovery errors; no invented commit SHA or maintainer identity fills remaining gaps.
- Two displayed release short hashes were recovered (Scenario `94cab3f`, RobLe3 `a2634b5`); they are reference points, not complete audited source pins. Most inspected text is mutable `main`/`master`; obtain full SHAs and content hashes before vendoring.
- Representative source review is not a repository-wide security audit. Remaining checks include every referenced script/hook, dependency lockfile and model loader; license notices for exact selected content; network destinations, credential handling, writes/deletion, MCP execution permissions, and tests on Windows/Blender 5.2.0.
- No creative-quality claim was independently reproduced. Self-reported tests are attributed as such. No GPU/RAM/disk/latency value was inferred from these projects; use existing local measurements and new isolated measurements only when authorized.
- Open-source code licensing does not establish footage/music rights, voice identity consent, or weights licensing. References remain excluded from exports and generative image inputs. A remote service approval path in any candidate does not weaken this rule.
