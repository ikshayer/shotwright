# Shotwright

**Shared contract for every agent working in this repository**, whichever model or tool
you are. Claude Code reads `CLAUDE.md`, which points here. Codex reads this file directly.

Shotwright is a local-first virtual filmmaking backend with horror-specialized creative
guidance. For agreed product requirements and the first milestone, read the
production plan (`PRODUCTION_PLAN.md`) before proposing or changing production behavior.

**Authoritative spec:** `Shotwright_PRD_v1.2.md`. Start with its
current requirements section, which supersedes older requirements that conflict with it.
Where this file and the PRD disagree, tell the human. The PRD governs.

**Measured facts live in §8.4 and `docs/SPIKE_FINDINGS.md`.** Five Phase 0 spikes measured
this machine. Do not re-derive those numbers from documentation, and do not invent one:
if a value is needed and not recorded, say so.

## Non-negotiable invariants

These are load-bearing. Violating one silently produces a system that looks correct.

1. **Project-local JSON is the source of truth. SQLite is a rebuildable index and job
   queue** (§10.0). Never make SQLite authoritative; an exported package must reopen
   standalone (AT-09).
2. **Concurrency lives at the API layer**, not the storage engine: `expected_version` on
   every mutation, 409 on conflict.
3. **Versioning is append-only.** New versions carry `supersedes`; artifacts are retained.
   Approval binds to `(shot_id, version)`; upstream change moves downstream to `stale`,
   it does not delete.
4. **Every filesystem write passes through the single path-containment helper** (FR-25).
   No exceptions, including temp files and logs.
5. **Determinism is a product feature** (FR-21, AT-05). Stochastic stages take a seed
   derived from `(shot_id, degrade_seed)`, **clamped to each filter's accepted range** —
   FFmpeg's `noise` caps `all_seed` at `INT32_MAX` and fails hard above it.
6. **`CameraProfile` fields are individually tagged post-only or rebuild-triggering**
   (§4.4). Post-only changes must never trigger a re-render; rebuild-triggering changes
   must invalidate through the dependency graph.
7. **Job failures are a closed enumeration** (`JobError`, FR-27), each classified
   retryable or terminal with a remediation hint. Startup and request validation
   failures are a *separate* family (containment, settings, version conflict) with their
   own types, mapped at the API boundary — they have no retry policy and do not belong in
   the job taxonomy. Never swallow an error, never return a silent fallback.
8. **Degradation never re-renders.** `PostProfile` transforms a master; `PerformanceEdit`
   transforms an audio take without regenerating speech (FR-32).

## This machine

Measured 2026-11-03/04; paths re-checked 2026-12-12 after a drive reorganisation moved
everything except Blender to `E:`. Paths are literal. The repo itself is at
`E:\Projects\AI-ML\shotwright`.

| | |
|---|---|
| Blender | `D:\Blender\blender.exe` — **5.2.0 LTS**, engine id is `BLENDER_EEVEE` (4.4's `BLENDER_EEVEE_NEXT` does **not** work here) |
| ComfyUI | `E:\AI\ComfyUI_0.44.0\ComfyUI_windows_portable` — **0.44.0**, embedded Python 3.13, torch 2.14.1+cu130; the version the code pins. The old 0.21.1 tree at `E:\AI\ComfyUI_3` holds the creator's own workflows and is retained, untouched; it cannot replace 0.44.0 |
| Image weights | `E:\AI\pipeline-models` — the four pinned Z-Image / RealGen files (`orchestrator/adapters/comfyui/profiles.py`), plain copies matching their pinned SHA-256 (checked 2026-12-12). Three FLUX.2 klein files (12 GB) remain beside them, unused since FLUX was removed |
| TRELLIS | `E:\AI\comfyui-trellis` (its own ComfyUI 0.44.0 and `.venv`, which also runs MatFuse); GGUF weights in `E:\AI\trellis2-gguf`, joined by junctions under `ComfyUI\models\Trellis2\` |
| FFmpeg | 8.1.1-full (Gyan), on PATH |
| GPU | RTX 5070 Ti Laptop, 11.94 GB, sm_120. Foreign baseline drifts 1.3–2.7 GB |
| RAM | 31.1 GB, and a browser routinely holds 9+ GB |
| Orchestrator env | `.venv` in this repo |
| Location sandbox | Agent-written Blender scripts run in a Windows AppContainer (profile `Shotwright.LocationBuilds`, kept between runs): no network, no access outside the per-run folder, a wall-clock limit and **no memory limit** (a Job Object memory limit also counts CUDA VRAM). `D:\Blender` is granted `ALL APPLICATION PACKAGES` read/execute (done once, elevated, 2026-12-14). OptiX, CUDA and EEVEE run inside it at full speed once warm |
| Review backend | agy (Antigravity CLI) is the audio/video reviewer, Qwen Omni the fallback (see below) |

**The ComfyUI tree is immutable.** Never `pip install` into `python_embeded`. The
orchestrator keeps its own `.venv` and owns ComfyUI's lifecycle, launching it with
`--disable-all-custom-nodes --whitelist-custom-nodes ...` — a third-party node
(`comfyui_smznodes`) patches core sampling and breaks generation with an opaque CUDA
error (spike 03).

**Detect, don't assume:** engine ids by assigning and reading back; node inputs from
`/object_info`; GPU devices explicitly pinned (this is a hybrid-graphics laptop and
Cycles enables the iGPU by default).

## Working rules

- **Before building, improving or briefing a scene, read `docs/SCENE_LESSONS.md`.** It is
  short, and it is advice from earlier scenes, not a set of rules.
- **Search before adding an abstraction.** Extend what exists rather than creating a
  parallel one. Do not create a file merely to make files smaller — only at a real
  responsibility boundary.
- **Measure, don't assume.** This project has repeatedly been wrong about documented
  values: official VRAM figures were differently scoped, a licence was misreported by its
  own README, `--reserve-vram` does not cap allocation, and NVML cannot measure a job's
  memory need. If a number matters, measure it and record where.
- **Report verification honestly.** Never say tests, type checks or builds passed unless
  you ran them. State what you did not verify.
- **Rights and consent are requirements, not etiquette** (FR-16). Asset licences are
  recorded per asset; voice identity needs consent, not just a licence; reference media is
  never packaged into an export nor fed to a generative model as an image input.
- **Model weights are executable input** (FR-25). Third-party loaders `torch.load()`
  without `weights_only`. Fetch only from pinned, hashed sources; prefer `safetensors`.

## Layout

```
Shotwright_PRD_v1.2.md    the spec
references/             REF-001 and the style bible (frames are gitignored, third-party)
docs/SPIKE_FINDINGS.md  measured findings of every research spike (spike code is in git history)
docs/filmmaking-knowledge/ filmmaking research: source register, technique cards, execution notes
docs/SCENE_LESSONS.md   what helped and what wasted time in earlier scene builds; guidance, not rules
spikes/                 only ignored `_work/` runtimes and assets remain; no tracked files
.venv/                  orchestrator environment (gitignored)
```

`_work/` directories are spike output and gitignored, but some are not disposable: several
hold live runtimes (the IndexTTS-2 checkout and venv at `spikes/05_voice/_work/index-tts`,
the MiniMax H3 runtime under `spikes/22_minimax_h3_workflows/_work/`) and the elevator
pilot's assets (`spikes/30_at18_found_footage/_work/`). Never delete a `_work/` folder
without checking what depends on it.

## Conventions

Python 3.11+ for the orchestrator, Pydantic v2 for entities, FastAPI for the API, pytest
for tests. Type hints on public interfaces. Prefer pure functions for anything
deterministic — the degradation chain, seed derivation, the dependency graph — so they can
be tested without a GPU, a renderer or a filesystem.

## Orchestrating (applies to whichever agent is driving)

Work on this repository is **delegated and adjudicated, never done alone**. Whoever
holds the session is an orchestrator first: it designs, dispatches, verifies and
decides. It does not hand-write what a sub-agent can write, and it does not accept a
sub-agent's report as fact.

**Roles.**

| Role | Agent |
|---|---|
| Implementation, including review-finding fixes | chosen per task: **agy Gemini 4 Hydrogen (high)** is the stronger implementer, for hard work (subtle correctness, security, concurrency, large redesigns); **Codex `gpt-6-luna` at `max`** has far more usage, for routine and small fix rounds, or when Hydrogen quota is short |
| Tests | a different agent from the implementer, writing from the spec (Claude Sonnet when Claude Code drives) |
| Review | Codex `gpt-6.1-sol` at `high` |
| Orchestrator | writes briefs, adjudicates, runs the real end-to-end checks, commits. It does not fix findings itself |

**Spawning sub-agents.** Any agent with a shell can spawn one. Codex:

```powershell
$env:CODEX_HOME = "$HOME\.codex"   # main account only; never .codex-alt
Get-Content -Raw brief.md | codex exec -m <model> -c model_reasoning_effort="<effort>" `
  --sandbox read-only|workspace-write -C <repo> -o out.md -
```

- **Use the main Codex account only** (`CODEX_HOME=$HOME\.codex`). Do not use
  `.codex-alt`; if main is out of quota, switch implementer or wait.
- **Always pass `-c model_reasoning_effort=`.** `~/.codex/config.toml` sets Sol and
  `high` globally, so a `-m gpt-6-luna` launch without it silently runs Luna at `high`.
- **Pipe prompts on stdin** (prompt argument `-`), never as an argument: PowerShell 5.1
  word-splits a multi-line argument containing an apostrophe (`don't` became
  `error: unexpected argument 'don't' found`) and mangles long arguments.
- `-o` writes only the final message, so a whole-package review costs a few lines of
  the orchestrator's context. This is the main lever for working cheaply.
- `--sandbox read-only` for review, `workspace-write` for implementation.

agy (Hydrogen), from the repo root, prompt on stdin, in agy's default mode (in print mode
`--mode accept-edits` soft-denies every shell command):

```powershell
cmd /c "agy --model gemini-4-hydrogen-high --sandbox --disable-slash-commands < brief.md > final.md 2> err.txt"
```

Make every agy brief run pytest with `-o faulthandler_timeout=300
-o faulthandler_exit_on_timeout=true` (a pytest inside agy's sandbox once hung for 8 h),
and run the long `tests/api` and `tests/service` suites outside its sandbox. Check quota
with `agy usage`.

**Rules that were learned the hard way here.**

1. **Never let one agent write both an implementation and its own tests.** It produced
   nine green tests over production code that could not run: a VRAM probe with no
   total-memory accessor, respawn callbacks defaulting to no-ops. The tests validated
   the fakes. A green suite proved nothing.
2. **Write a contract first, then run implementer and test author in parallel from it.**
   Neither reads the other's output. Where they disagree, the contract decides and the
   disagreement is a finding. Done this way the same package produced 12 honest
   failures naming nine real defects — see `orchestrator/jobs/CONTRACT.md`.
3. **Tell test and review agents to report, not fix.** Adjudication stays in one place.
4. **Partition by file** and create package skeletons before dispatching, so concurrent
   agents cannot collide.
5. **Verify independently.** Re-run the suite yourself. Check a claimed enumeration
   against the spec. Every report so far has been honest; that is not a reason to stop.
6. **Ask what they could not do.** The admissions are the most valuable lines in a
   sub-agent report, and have repeatedly exposed gaps in the contract itself.
7. **Review is cheaper than rework.** One read-only review pass returned 18 HIGH
   findings; one discarded package cost far more than several reviews.
8. **A green suite is not enough where real tools are involved.** After every
   implementation round that touches Blender, the sandbox or another real runtime, run
   `ruff check --select F821,F841,F811,F401` on the changed files and a real end-to-end
   run through the API. On the script-built locations work the full suite passed
   through an undefined name, an NTFS permission bug (a file moved into place keeps the
   ACL of the folder it was created in, so a rewritten sandbox input lost its grant) and
   a Blender 5.2 property that does not exist; only real runs caught them.


## Audio/video review: agy first, Qwen fallback (advisory)

`review_audio` uses agy (Antigravity CLI, Gemini) when its setup stage is ready, and the
local Qwen Omni helper otherwise; see `orchestrator/adapters/agy/CONTRACT.md`. agy needs a
one-time consent in setup, because review audio and frames go to Google through the user's
own agy sign-in. It hears `.wav`/`.mp3` and sees images, not `.mp4`, so Shotwright sends the
whole clip's audio as one file plus extracted frames. If agy runs out of quota the review
fails with the reset time; it never silently switches to Qwen.

How far to trust it (measured on the elevator pilot, 2026-12):

- **Trust** agy's timings for clear, prominent sounds and its realism critique (too-clean
  noise floor, dry clicks, abrupt starts).
- **Verify** what it says a sound *is* (it heard synthetic breaths as static, and invented
  screams), and treat a sound it did not hear as unknown, not absent. Pass the planned
  sound events so Shotwright lists matched, unplanned and unheard events.
- **Verify every picture claim**, on-screen text and numbers first: it read the twist
  floor "3" as "33".

Qwen Omni, the fallback, is far weaker (it invented events and truncated at its token
limit). Read `orchestrator/adapters/qwen/README.md` and
`orchestrator/adapters/qwen/CREATOR_INTENT_AND_REVIEW.md` before using it directly.

From this checkout, use the existing orchestrator Python with `-B -m orchestrator.adapters.qwen`:

- `analyze --media <project-relative-file>` for reference observations.
- `review --media <project-relative-file> --brief-file <project-relative-UTF8-brief>` for generated-audio review. A nonempty intended-sound brief is required; intentional hiss/distortion may be desirable.
- `inspect` checks local runtime presence without model loading; `--dry-run` on analyze/review probes and plans without inference.

Defaults are 25-second windows, 2-second minimum overlap and 500 output tokens per window. End-anchored windows may overlap more. Inputs/reports stay inside this repository; the real backend uses the already isolated spike23 runtime, not the orchestrator/ComfyUI environment for model loading. Do not start competing GPU work, install into existing environments, stop unrelated apps, bypass admission guards or retry automatically.

Read the saved JSON/Markdown paths returned by the CLI. Retain raw Qwen text, window/source times, intent brief, signal metrics, EOS/cap and partial-coverage/error flags. Distinguish creator direction, model claims and measured facts. Qwen advice is supplementary and does not approve versions or establish semantic truth. The standalone helper and managed review operation share the repository GPU execution slot with other wired jobs. Foreign GPU apps remain outside that slot.

## MiniMax H3 production requirements and adapter controls

- Before using H3, read `orchestrator/adapters/minimax_h3/README.md`, the adapter contract, and `orchestrator/adapters/minimax_h3/CREATOR_PROMPT_RUN.md`. Preserve the creator prompt byte-for-byte after UTF-8 decoding and keep the mode video-plus-prompt only.
- Bind the source to a hash-matching MASTER or DEGRADED receipt for the requested historical Shot version; never use references or unbound video. `expected_version` is the current mutation token, separate from `shot_version`.
- H3 is required for captured narrative footage in the agreed production design. The adapter stays disabled until positive operator VRAM/RAM/disk reservations and throughput floor are configured. Check the live schema and `_BASELINE_SHAPES` in `orchestrator/adapters/minimax_h3/core.py`. Other shapes require `experimental=true` and all existing guards. The pilot handoff uses the 8-second, 384x288, 24 fps, 20-step baseline.
- Obtain creator approval of the first representative look and the episode H3 budget. Within that budget, Claude can proceed when the preview validates the shot. Escalate material look changes, a key event that cannot be preserved, or a request exceeding the budget.
- Do not add automatic H3 retries. Do not install, download, or mutate pinned model/runtime environments. H3 and the default wired GPU queues share the repository-root execution slot with the Qwen native helper; foreign applications and standalone historical spikes are not covered.
- Treat outputs as immutable, unapproved candidates with provenance and relative bundle links. Candidate generation preserves existing masters and approvals. Promotion is an explicit, version-bound action requiring a matching review and the configured approver permissions. Inspect remains model-free.
