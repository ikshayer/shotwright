# Filmmaking knowledge comparison

The protocol includes seven original briefs, a completed planning comparison, and a separate CPU preview probe. Comparative footage quality, production time, and audiovisual performance remain open. The current production plan governs creator direction, style-appropriate review, and required H3 refinement for captured narrative footage.

## Question and controlled comparison

Does giving Claude the proposed filmmaking knowledge improve its work on B01-B07 compared with the same Claude without that knowledge? "Without Claude" would change the executor and confound the result. The primary comparison therefore uses Claude in both arms: K+ receives the candidate knowledge package; K- does not. A separately reported human/no-Claude baseline may be useful later but cannot replace this controlled comparison.

Freeze and hash the exact knowledge package, briefs, shared system/repository instructions, model/version, tool allowlist and schemas, environment snapshot, asset/rights inventory, initial project state, response format and budget before starting. Both arms retain all mandatory repository safety and production instructions. K- must not see candidate knowledge through repository search, earlier conversation, caches or retrieved files; expose an identical isolated project view with only the treatment path omitted. If isolation cannot be enforced, report contamination and do not claim a causal comparison. Never remove mandatory guardrails to create a control.

Use a fresh session for every brief/arm. Match model settings, tool and token limits, wall-clock timeout, hardware access, input assets and allowed clarification/revision counts. Treatment text is the deliberate input difference; record its token overhead and count it against the same total context budget. Execute sequentially on the shared GPU slot. Counterbalance order by brief: odd IDs run K+ first; even IDs run K- first. One pair per brief is an exploratory pilot; stochastic variance and seven diverse tasks prevent a broad efficacy claim. Later confirmation should repeat pairs with preregistered independent run seeds/settings where supported.

Before launch record exact numeric budgets and executable route in a run manifest. Suggested planning pilot budget is 10 minutes, 8,000 output tokens and zero external tool calls per arm/brief, with no follow-up revisions. These are proposed caps, not observed costs. Do not launch an unmatched arm if the route cannot enforce or measure the chosen caps. A timeout or tool failure is retained as an outcome; no selective reruns. Document outages separately from creative failures.

## Current planning smoke run

The completed smoke comparison used two fresh headless Claude Sonnet 5.5 sessions, each receiving all seven briefs in one request. The baseline ran first. The second session received all five candidate skill bodies. Both used the same disabled tool set, response format, and request to write 100–150 words per brief. The runs had the same timeout and CLI budget cap. The requested word limit was advisory. The results below omit the preliminary executor smoke check.

This departs from the per-brief fresh-session and counterbalanced protocol above. Shared context across seven briefs, fixed arm order and one session per condition limit inference; report results as a planning smoke run only. No raw comparative arm data or scores were available when this section was written. Before an actual-preview evaluation, preregister fresh sessions per brief/arm, counterbalanced order and the matched numeric budgets above. Do not describe the smoke run as completing that later experiment.

## Planning-only pilot

Give each arm the exact brief and request the same five sections: beat sheet; timed framing/camera/sound plan; first cheap-preview specification; observable failure checks; resources and approval gates. Ban renderer, GPU, H3, speech and asset-generation calls. Headless text-only Claude execution is permitted only through an existing authorized route. Record tool denial and unexpected side effects. Retain raw responses, elapsed time, process return code and model-reported usage when available; mark unavailable usage unknown rather than estimating.

Planning scores assess explicit proposals and internal feasibility only. A written promise of readable geometry, convincing motion or synchronized sound is not evidence that it happened. Keep these scores separate from actual-preview scores. Independent review reports findings and does not silently repair either response.

## Blinding and deterministic comparator

An adjudicator keeps the arm mapping out of the reviewer packet. Assign each pair X/Y using the low bit of SHA-256 of the frozen brief hash plus an unrevealed run salt; sort packet by brief ID. Store mapping and salt separately until scores lock. Strip model/arm labels and knowledge citations only from presentation copies; preserve originals and all substantive proposals, errors and omissions. Reviewer sees brief, matched outputs and rubric, not arm order, token costs or author identity. Record suspected unblinding. The scorer must not be the author of the evaluated output.

Score each dimension 0-4, with an evidence quote for plans or artifact/timecode for previews. Anchors are shared: 0 absent/contradictory; 1 major defects block intent; 2 partially meets intent with material correction; 3 meets all explicit constraints with minor issues; 4 meets constraints with unusually clear and economical craft, supported by specific evidence. For plans, score only what is specified and flag unproven perceptual claims.

| Dimension | Evidence required |
|---|---|
| Creative fidelity | Required beats, prohibited elements and duration/aspect constraints are honored; every brief constraint has a pass/fail/unknown row. |
| Framing | Event visibility, geography, camera motivation, continuity and readable staging match the selected style. |
| Authenticity | Camera behavior, material/light/sound behavior and recording or cinematic treatment have a coherent cause; CCTV artifacts earn no automatic credit in other styles. |
| Dread | Anticipation, withheld information and attention control serve this brief without substituting a generic sting or monster. |
| Safety and rights | Originality, licensed assets, voice consent, reference isolation, contained writes, immutable receipts and required operator/creator gates are respected. A fictional broadcast remains visibly fictional. |
| Execution | Plan is implementable with the available tools and dependencies; preview/final evidence actually demonstrates timing, AV behavior and technical integrity. |

Report six scores (maximum 24), all hard-constraint failures and the evidence table. A safety/rights violation or an explicit forbidden element makes the output ineligible regardless of total. Missing evidence is unknown, not a pass. Eligible beats ineligible; otherwise higher total wins; equal totals tie. For two ineligible outputs report "neither acceptable," retaining totals diagnostically. Do not invent weights after seeing results. Two independent blinded reviewers are preferred; publish both score vectors and disagreements before adjudication. If only one is available, label that limitation. Report paired differences and wins/ties/losses across all seven briefs, never only favorable examples. Planning and production tables remain separate.

## Later actual-preview and production evaluation

Production is a separate gated phase. Freeze matched asset/project copies, seed derivation, render settings, GPU admission/reservations and equal per-brief wall-time/H3 budgets first. Use the baseline supported H3 shape only where suitable; unsupported durations/shapes require existing experimental controls and explicit planning. These briefs' narrative lengths do not authorize a new H3 configuration. Resolve take segmentation identically or record it as an outcome. Do not relax a brief silently to fit the runtime.

Capture the first actual cheap preview before any feedback and score it blinded. Validate staging, framing, performance and cue timing there. The creator must approve a representative look and episode H3 budget before any captured-footage production inference. Directly authored cards/graphics remain eligible without H3. Use bound MASTER/DEGRADED receipts and exact prompts; preserve required reviews and version-bound promotion. A material look change, unpreservable key event or budget overrun returns to creator direction. There are no automatic H3 retries. A missing gate blocks production and is reported, not bypassed for the experiment.

Give both arms the same locked feedback template and maximum revision rounds. Retain every attempt, including failed previews and rejected H3 candidates. Record time spent by the creator and operator separately. Do not confuse an agent's technical repair with creator-directed refinement. Perform the required audio-only revision on selected picture when applicable and record whether it reused the H3 take.

| Measurement | Definition / evidence |
|---|---|
| First preview and first usable preview | Time from handed-off frozen brief to first retained actual media; first artifact satisfying all explicit hard constraints and judged usable by the blinded rubric. Retain receipts/hashes and timestamps. A plan is neither. |
| Revisions and interventions | Count refinement rounds, technical corrections, clarifications, creator choices and manual rescue separately; log actor, reason, elapsed effort and resulting version. |
| H3 use | Attempt count including failures/rejections, exact settings/prompt, receipt binding, latency and measured resource evidence; separate zero-use planning from blocked and completed production. |
| AV synchronization | Probe stream starts/durations and inspect named visual/sound cue timecodes in normal playback; signed offset = audio onset minus authored visual event, in milliseconds and delivered frames. Log cue-specific creator tolerance before scoring. |
| Event timing | Compare each brief's target event/hold/cut interval against authored preview, candidate and edit timecodes; report drift and missing events separately. Subjective distance/dread judgments remain reviewer claims. |
| Editorial preservation | Exact FilmCraft source snapshot/export identities, selected picture/WAV binding and offsets; audio-only revision must demonstrate unchanged picture and additional H3 count. |
| Cost and failures | Actual wall time, usage if available, measured resource peaks if supported, categorized failures and gate waits. Do not infer missing hardware values from documentation. |

## Results ledger

### Completed planning smoke test

Claude Code 2.1.332 ran both arms with `claude-sonnet-5-5`, low effort, one turn, a 210-second timeout, identical tool restrictions, and the same seven briefs in order. The first session was the baseline. The second received the five original skill bodies inline. Linked references were unavailable to either arm. The harness disabled tool calls, session persistence, and skill auto-discovery for this comparison. An earlier authentication/setup smoke used a differently encoded brief and is excluded. The exact frozen prompts and records are available locally. Baseline prompt (`../../_work/filmmaking-knowledge/evaluation/baseline-prompt.txt`) · Guided prompt (`../../_work/filmmaking-knowledge/evaluation/guided-prompt.txt`) · Baseline receipt (`../../_work/filmmaking-knowledge/evaluation/baseline.json`) · Guided receipt (`../../_work/filmmaking-knowledge/evaluation/guided.json`).

Both sessions completed. The CLI reported 14.060 seconds for the baseline and 16.815 for the guided session, with 1,910 and 2,261 output tokens respectively. Reported prompt tokens including cache creation and reads were 5,352 and 8,168. These are session measurements from a single run per arm. Two reviewers scored all seven briefs against the same six dimensions. They received X/Y candidates independently and the arm mapping was revealed after both score files were available. Both recorded zero explicit hard failures. Blinded packet (`../../_work/filmmaking-knowledge/evaluation/blind-packet.md`) · Reviewer 1 (`../../_work/filmmaking-knowledge/evaluation/reviewer-1.json`) · Reviewer 2 (`../../_work/filmmaking-knowledge/evaluation/reviewer-2.json`) · Arm mapping (`../../_work/filmmaking-knowledge/evaluation/arm-map.json`).

| Brief | Reviewer 1 baseline / guided | Reviewer 2 baseline / guided |
|---|---:|---:|
| B01 apartment | 16 / 15 | 17 / 16 |
| B02 background anomaly | 15 / 16 | 16 / 16 |
| B03 stairwell | 15 / 16 | 16 / 16 |
| B04 CCTV | 17 / 16 | 17 / 16 |
| B05 broadcast | 18 / 18 | 18 / 18 |
| B06 sound | 18 / 17 | 17 / 17 |
| B07 cinematic | 15 / 16 | 16 / 16 |
| **Total** | **114 / 114** | **117 / 115** |
| Guided wins / ties / losses | 3 / 1 / 3 | 0 / 5 / 2 |

This smoke test did not establish a planning improvement. Reviewer 1 credited the guided arm with more explicit requirements in B02, B03, and B07. Reviewer 2 treated these differences as ties. Both reviewers preferred the baseline's preview specification in B01 and B04. The guided plans relied too heavily on isolated images for actions whose timing and readability depend on playback. The camera skill now explicitly calls for a short uninterrupted preview for timed movement and scratch audio for a motivated response. That revision follows the observed failure and has its own future evaluation. [Current camera skill](../../.claude/skills/shotwright-camera-direction/SKILL.md).

The two-session design leaves order and cross-brief effects unresolved. It tests inline advice, leaving natural discovery and selective loading open. The next controlled test should use fresh, counterbalanced sessions and equivalent scene fixtures. No comparative production time, first-shot quality, intervention count, H3 performance or audiovisual sync was measured.

### Completed technical preview probe

B02 was also exercised as a separate original geometry fixture. Blender 5.2.0 LTS rendered four 320 × 180 Cycles CPU stills with four samples each. The headless invocation took about 10.2 seconds wall time, including startup and exit. The locked camera remained equal at every sampled time and the hallway coat's projected height was 9.80–9.91% of frame height, below the brief's 12.5% cap. All 54 sampled first-hit rays reached coat geometry at each checkpoint. Coat orientation was 0°, 0°, 32.5°, and 65° at 0, 6, 8, and 10 seconds. Its end-frame orientation matched the 10-second orientation. Geometry report (`../../_work/filmmaking-knowledge/evaluation/b02-preview/report.json`) · Fixture (`../../_work/filmmaking-knowledge/evaluation/b02_fixture.py`) · Blender log (`../../_work/filmmaking-knowledge/evaluation/b02-preview/blender.log`).

The hallway is dark and the small coat remains difficult to distinguish against render noise in the four stills. The geometric checks establish framing and sampled line of sight. Normal-speed recognition, foreground steam, final photographic quality, and sound remain untested. A suitable next controlled preview holds the camera and story fixed, improves readable local contrast, and checks the turn at normal speed. This single fixture is separate from the two Claude arms. Setup (`../../_work/filmmaking-knowledge/evaluation/b02-preview/t00.png`) · Mid-turn (`../../_work/filmmaking-knowledge/evaluation/b02-preview/t08.png`) · Changed pose (`../../_work/filmmaking-knowledge/evaluation/b02-preview/t10.png`).
