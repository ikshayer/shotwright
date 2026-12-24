# Shotwright filmmaking knowledge curation

The initial collection covers horror direction, camera direction, photographic realism, sound and editing, and shot review. It connects **12 transferable techniques** to the existing horror corpus, professional educational evidence, and Shotwright's current production capabilities. The creator still chooses the look, story, and workflow. The materials are ready for planning and inexpensive preview evaluation.

| Deliverable | Where to find it |
|---|---|
| Corpus integrity, exact video inventory, contradictions, and A–J coverage | [CORPUS.md](CORPUS.md) |
| Existing skill discovery, license and security audit, adoption decisions | [OPEN_SOURCE.md](OPEN_SOURCE.md) |
| Professional sources, book access, 21 attributed cards, bounded educational extraction | [PROFESSIONAL_SOURCES.md](PROFESSIONAL_SOURCES.md) |
| Synthesized creative techniques, alternatives, failure modes, and checks | [TECHNIQUES.md](TECHNIQUES.md) |
| Verified interfaces, production constraints, and execution gaps | [EXECUTION.md](EXECUTION.md) |
| Seven original briefs and matched Claude evaluation | [BRIEFS.md](BRIEFS.md) · [EVALUATION.md](EVALUATION.md) |

The completed two-session Claude planning test had mixed results. One blinded reviewer scored the arms equally overall and the other favored the baseline by two points across seven briefs. Both identified weaker motion-preview plans on two guided cases. A separate CPU Blender probe verified the small anomaly's geometry and sampled timing, while its stills exposed a readability problem. This supports tightening the preview guidance and testing footage before making claims about production quality. [Measured results](EVALUATION.md#results-ledger).

## Coverage and next acquisition

The model-observed corpus yields strong visual examples. It is thin where the image cannot establish the underlying decision, tool setting, or intended audience effect. Professional testimony and instruction add reasoning. Neither source family establishes transfer to Shotwright without a local experiment.

| Curriculum | Evidence now | Highest-value next acquisition or experiment |
|---|---|---|
| A · Directing | Professional staging, director testimony, critique exercises | Compare the same beat with viewer knowledge ahead of and aligned with character knowledge. Record where first viewers notice the clue. |
| B · Cinematography | Framing, movement and space across genres, professional staging, authoring tools | Compare lens/distance pairs with matched framing and delivery crop. Inspect what changes behind the subject and which regions become occluded. |
| C · Found footage | Strong observational examples, including camera set-down and diegetic perspective changes | Test walk–stop–listen–turn and set-down timing with simple body proxies. Acquire more first-person operator testimony about why they keep recording. |
| D · Horror | Examples of withheld information, delayed threat cues and explicit reveals | Compare an early anomaly and delayed payoff with a quiet opening in the same scene. Keep the number of available clues and the total runtime controlled. |
| E · Writing and storyboarding | Public directing exercises and staging-to-beat principles | Obtain a lawful script-to-sequence breakdown. Compare alternative storyboard coverage for the same creator-authored beat. Seek serialized story development evidence. |
| F · Lighting and realism | ARRI light-quality principles, local material guidance, provisional light observations | Compare practical size and spill at similar exposure in a cheap lit preview. Acquire exposure, lens, sensor and color continuity expertise from Brown or ARRI. |
| G · Animation and blocking | Blender Studio practice and FilmFlow research, partial local authored evidence | Test rough contact and concurrent environmental actions before polish, then study professional camera-operator and visible character performance. |
| H · Sound | Professional room-tone, spotting and playback guidance, time-coded model examples | Verify offscreen approach on normal playback and phone speaker. Seek source-distance, device mic, speech performance and audio-bridge demonstrations. |
| I · Editing and pacing | Professional trim and real-time judgment guidance, interim pair timings | Compare a hold, cut and sound bridge in the same FilmCraft edit. Review both a readable analog card and a quiet scene without telling viewers the target moment. |
| J · Evaluation | Professional critique and technical gating, local receipts and named-cue checks | Run paired cheap previews under the seven original briefs. Measure where readers notice the cue separately from mechanical failures and creator approval. |

**Priority 1** is practical evaluation of cue visibility, believable camera reaction, room perspective, and timing using existing preview tools. These gaps affect the first takes immediately. Use one original scene and change one variable per comparison. Record the source, measured result, and remaining uncertainty alongside the technique.

**Priority 2** is a small batch of educational evidence on blocking and camera behavior, motivated low light, and offscreen sound. The first public-video Gemini request was blocked by the provider's location restriction. Use the attributed text evidence and lawful source materials meanwhile. When video analysis is available, start with the two verified-runtime candidates and inspect the cited moments before promotion to curated evidence. [Educational source plan](PROFESSIONAL_SOURCES.md#three-bounded-official-video-candidates).

**Priority 3** is deeper reading in continuity, exposure, editing, and sound design. Acquire the books through an owned copy, library, or publisher. Start with Brown for optics/exposure, Rabiger and Hurbis-Cherrier for staging exercises, and Sonnenschein or Murch for sound and editorial decisions. Independent acquisitions for serialized storytelling, actor direction, platform packaging, and viewing response become useful when those problems reach production. [Book access ledger](PROFESSIONAL_SOURCES.md#six-nominated-books-honest-acquisition-status).

## Curated skills

The shared Agent Skills format gives each skill a `SKILL.md` with `name` and `description`. Use one skill or combine the ones that address the current creative decision. Examples are original. Details and evidence live in the spike rather than being copied into each entrypoint.

| Skill | Use when |
|---|---|
| [shotwright-horror-direction](../../.claude/skills/shotwright-horror-direction/SKILL.md) | Turning an idea into beats, redistributing viewer knowledge, or balancing psychological dread and a payoff. |
| [shotwright-camera-direction](../../.claude/skills/shotwright-camera-direction/SKILL.md) | Choosing composition and coverage, designing a recording motive, or choreographing and checking camera movement. |
| [shotwright-lighting-realism](../../.claude/skills/shotwright-lighting-realism/SKILL.md) | Making practical light, exposure, surface response, or a reveal believable at delivery size. |
| [shotwright-sound-editing](../../.claude/skills/shotwright-sound-editing/SKILL.md) | Placing cues, comparing holds/cuts, shaping room tone, timing graphics, or revising FilmCraft audio. |
| [shotwright-shot-review](../../.claude/skills/shotwright-shot-review/SKILL.md) | Diagnosing one take, separating creative judgment from technical defects, or comparing an H3 candidate and its edit. |

Claude Code discovers the canonical files under `.claude/skills/` from the repository. Invoke `/shotwright-camera-direction` or allow discovery from its description. Codex can read the same `SKILL.md` by path. For automatic Codex discovery, a local skill-folder symlink under `.agents/skills/` can point to the canonical Claude directory. The two hosts do not need separately maintained skill bodies. This checkout has no Codex discovery links. [Agent Skills specification](https://agentskills.io/specification) · [Claude Code skills](https://code.claude.com/docs/en/skills) · [Codex skill locations](https://learn.chatgpt.com/docs/build-skills#where-codex-loads-local-skills).

## Cross-source conclusions

- **Attention can change inside a hold.** Professional blocking describes actor, object and camera staging together. Horror cases show a fixed frame gaining new meaning through an offscreen cue or a visible detail. Moving or cutting remains useful when the next viewpoint reveals information the current frame cannot. [T-01 and T-02](TECHNIQUES.md#t-01-plan-the-change-in-viewer-knowledge) · [Skill audit](OPEN_SOURCE.md).
- **Camera behavior follows the viewpoint.** Smooth motion can support a deliberately controlled cinematic movement. A hesitant start, incomplete reframe or still camera with offscreen action can express an operator's uncertainty. Declared movement needs a geometry and playback check before refinement. [T-03 and T-04](TECHNIQUES.md#t-03-give-the-recording-a-reason-to-continue) · [Local execution X-03 and X-04](EXECUTION.md#x-03).
- **Style recipes depend on the story.** Some external skills prescribe continuous motion or music. Those defaults can obscure dialogue and room tone, and they conflict with existing examples of useful stillness. Early anomaly timing is a hypothesis from eight pairs. A cold open, sustained wait, and delayed recognition remain available choices. [Skill audit](OPEN_SOURCE.md) · [Spike 31 synthesis](../SPIKE_FINDINGS.md#31--viral-horror-study-breakouts-versus-controls).
- **Creative and mechanical checks serve different decisions.** A physically possible camera path can still make a clue unreadable. An evocative candidate still needs checks for the named events, sound alignment, exact version, and creator approval. [T-11 and T-12](TECHNIQUES.md#t-11-review-intent-and-mechanical-validity-independently) · [Execution X-08 through X-11](EXECUTION.md#x-08).

## Storage and future orchestration

Keep the Markdown source register, technique cards, execution notes, and canonical skills in the repository. Use `_work/` for original model records, experiment prompts and responses, and provisional local measurements. Existing Shotwright project JSON and artifact receipts continue to own production state. Third-party media, transcript dumps, keys, and restricted reference assets stay outside the repository's shareable knowledge. Creator preferences can link to a project or episode and remain distinct from source-backed craft guidance.

Use explicit links and stable IDs. A source entry needs author and URL, inspected section or time range, access and rights, and revision or verification date. An observation needs a source ID and an evidence category such as expert statement, model observation, or interpretation. A technique needs its problem, scope, alternatives, supporting source IDs, execution options, and verification status. An experiment needs brief/version hashes, result and outcome status. Keep superseded guidance reachable when older results cite it.

Start with local full-text search and small metadata filters for discipline, style, production stage, intent, and confidence. A useful response can return technique ID, one-sentence fit, scope, and a source link, then load more only when requested. If MCP exposure helps, begin with a read-only index and per-technique resources. Keep any generated index rebuildable from the Markdown. Keep selection under the agent's control and approval under the creator's control.

Test retrieval on the seven representative briefs before adding semantic search. Compare whether exact terms and synonyms find a useful technique, surface a deliberately different approach, and retain evidence links within a fixed context budget. A retriever that routinely misses paraphrases or requires unwieldy keyword vocabulary would justify a small semantic experiment against the full-text baseline. The present twelve-card collection needs no vector database or knowledge graph.
