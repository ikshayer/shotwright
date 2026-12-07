# Shotwright

[![tests](https://github.com/ikshayer/shotwright/actions/workflows/tests.yml/badge.svg)](https://github.com/ikshayer/shotwright/actions/workflows/tests.yml)

Shotwright is an MCP server that turns your own AI assistant, such as Claude or Codex, into a
horror film crew on your PC. It gives the assistant tools to build scenes in Blender, generate
images, sound and footage with local models, and assemble the cut. It also gives craft guidance on
horror direction, cinematography and sound design. You stay the director: the assistant plans and
produces, and you decide what is approved.

Behind the MCP server is a local FastAPI orchestrator. A resource-aware job queue guards every GPU
stage, and everything the system produces carries a provenance receipt.

**At a glance:** 5,700+ tests run in CI on every push · 63 design contracts beside the code they
govern · 32 research spikes with measured findings · about 55,000 lines of Python.

## What your AI gets

- **84 tools, generated from the API's route table.** They cover projects, scripts, locations and
  shots; scene builds and renders; image, sound, speech and footage generation; prop meshes and
  surface materials; licensed asset
  sourcing; analog degradation; cut assembly and review. The tools cannot drift from the API,
  because they are derived from it.
- **Craft guidance it can read.** Five references are served as MCP resources under
  `shotwright://references/`: horror direction, cinematography, sound design, scene realism and
  preview review. They draw on the filmmaking research in `spikes/32_filmmaking_knowledge`.
- **Guard rails.** A job starts only when the GPU, RAM and disk it needs are free. Sound is
  licence-checked before it downloads. Approvals stay with you.

## How it works

```mermaid
flowchart LR
    Agent["AI agent<br/>Claude Code, Codex"] -- "MCP tools generated<br/>from the route table" --> MCP["shotwright-mcp"]
    MCP -- "HTTP on loopback,<br/>token required" --> API["FastAPI orchestrator<br/>typed operations"]
    Creator["Creator"] -- "CLI: review<br/>and approve" --> API
    API --> Services["Services<br/>scripts, shots, sourcing,<br/>credits, approvals"]
    Services --> Freesound["Freesound<br/>CC0 and CC-BY sounds"]
    Services --> Queue["Job queue<br/>GPU, RAM and disk admission,<br/>watchdog, retries"]
    Queue --> Blender["Blender<br/>scene build and render"]
    Queue --> Comfy["ComfyUI<br/>images, TRELLIS.2 meshes,<br/>Stable Audio 3"]
    Queue --> MatFuse["MatFuse<br/>surface materials"]
    Queue --> H3["MiniMax H3<br/>audiovisual generation"]
    Queue --> TTS["Speech<br/>Piper, IndexTTS-2"]
    Queue --> Post["FFmpeg<br/>analog degrade, cut assembly"]
    Queue --> Qwen["Qwen2.5-Omni<br/>advisory review"]
    Services --> Store[("Project store<br/>versioned records, receipts")]
    Queue --> Store
    Store --> Export["Portable export<br/>cut, sources, credits"]
```

An agent sees only the operations it may use. Approvals are creator-only: they are left out of
the MCP tool list and run from the CLI, unless the creator opts in with
`approvals.agent_may_approve`.

Each long-running stage is a queued job. The queue admits a job only when the GPU, RAM and disk it
declares are actually free, watches its progress, and classifies every failure into a fixed error
taxonomy with a retry policy.

Blender owns the scene and performance. Local MiniMax H3 generates captured narrative footage.
FFmpeg assembles the cut and applies the analog look deterministically. The production design
supports found footage, analog horror and conventional cinematic horror.

The requirements document and production plan are kept private. The public specification is the
set of `*_CONTRACT.md` files beside the code they constrain, together with the conformance tests
that enforce them.

## Why it is built this way

- **Agents operate it, people judge it.** Every capability is an HTTP operation with a typed
  request model, and the agent tool manifest is derived from the live FastAPI route table rather
  than hand-maintained, so the tools cannot drift from the API.
- **Provenance is not optional.** Generated outputs carry receipts recording the model, inputs and
  the hash of the script that produced them. Asset credits are collected per episode, and the
  credits endpoint reports **publication blockers** — assets whose licence or reuse scope does not
  clear redistribution.
- **Sound arrives with its rights attached.** Freesound originals are acquired only under CC0 or
  CC-BY. The licence is resolved from the provider's exact licence URL before anything downloads,
  and the attribution flows into credits. Local Stable Audio 3 Medium takes run on the owned
  ComfyUI with weights verified by hash. They stay publication blockers until the creator clears
  them.
- **Long work is queued, not blocked.** Scene builds, renders, generation and degradation are
  submitted to a job queue and answered with a job record; the rest of the API stays responsive.
- **Review is advisory, never automatic.** A local Qwen2.5-Omni helper watches a take and writes
  notes on it — `joint` audio-and-video together, or `audio` alone — judged against a creator's
  stated intent. Reports are advisory. The managed review operation queues behind production GPU
  work. A standalone helper also exists for local analysis.
- **Determinism where it matters.** Post profiles and timeline assembly are reproducible so a shot
  can be re-derived rather than remembered.

## Install

Requires Python 3.11+ on Windows. The orchestrator and its tests run without a GPU.

```bash
python -m venv .venv
.venv/Scripts/pip install -e ".[dev]"
```

Each production stage uses its own local tool: Blender for scenes, a ComfyUI install with pinned
weights for images and Stable Audio, MiniMax H3 for footage (an NVIDIA GPU with 12 GB), Piper or
IndexTTS-2 for speech, and FFmpeg for post. Point the settings file at the ones you have, then run
`shotwright doctor` to see what is ready.

## Connect your AI

Make a token once and keep it in the environment, never on a command line. In PowerShell this
stores one in your user environment without displaying it (open a new terminal afterwards):

```powershell
$token = python -c "import secrets; print(secrets.token_hex(32))"
[Environment]::SetEnvironmentVariable("SHOTWRIGHT_TOKEN", $token, "User")
Remove-Variable token
```

Then start the server, which reads it from there (with `.venv` activated, or call
`.venv\Scripts\shotwright-serve`):

```
shotwright-serve --project-root <dir>
```

Register the MCP adapter with a project `.mcp.json`. It references the token by
environment-variable expansion and does not contain it. An MCP client does not activate
the virtualenv, so give the command's full path:

```json
{
  "mcpServers": {
    "shotwright": {
      "command": "<repo>/.venv/Scripts/shotwright-mcp",
      "env": { "SHOTWRIGHT_TOKEN": "${SHOTWRIGHT_TOKEN}" }
    }
  }
}
```

Never commit the token. Tools are prefixed `pipeline_`. Uploads are CLI-only. The craft guidance
is served as `shotwright://references/horror-direction`, `cinematography`, `sound-design`,
`scene-realism` and `preview-review`.

## Command line

The CLI exposes one subcommand per API operation, in both `snake_case` and `hyphenated` form.
Approvals and uploads are made here:

```bash
shotwright --project-root <dir> health
shotwright --project-root <dir> create-project --help
shotwright --settings settings.toml list-projects
```

Run the tests with `pytest`.

### Props

Set props are generated rather than modelled, one reviewed GPU job at a time. Each step
writes an immutable receipt, and the agent inspects the result before paying for the next:

```mermaid
flowchart LR
    A["generate_prop_reference<br/>Z-Image photo"] -->|inspect image| B["generate_prop_mesh<br/>TRELLIS.2 GLB"]
    B --> C["render_prop_turntable<br/>four views in Blender"]
    C -->|choose front, measure size| D["register_prop<br/>model Asset"]
    D --> E["placement in the scene"]
    F["generate_surface_maps<br/>MatFuse material"] -.->|optional surface detail| E
```

TRELLIS runs in its own managed ComfyUI with hash-pinned weights and custom nodes, and
MatFuse runs under its own interpreter; both are configured in the `[trellis]` and
`[matfuse]` settings sections and checked by `doctor`. The practical guidance and measured
timings are in the `scene-realism` reference.

## Layout

| Path | What lives there |
|---|---|
| `orchestrator/api` | FastAPI app, route table, CLI, generated tool manifest |
| `orchestrator/domain` | Entities and invariants: projects, episodes, shots, scenes, assets |
| `orchestrator/service` | Business logic: scripts, dependencies, sourcing, credits, H3, compose |
| `orchestrator/adapters` | External tools: `blender`, `comfyui` (images, TRELLIS.2 meshes and Stable Audio 3 Medium), `matfuse`, `minimax_h3`, `tts`, `audiopost`, `perfedit`, `postprofile`, `timeline`, `export`, `assets`, `freesound` |
| `orchestrator/adapters/qwen` | Local Qwen2.5-Omni review helper, standalone and advisory-only |
| `orchestrator/jobs` | Job queue and journal |
| `orchestrator/store` | On-disk project store |
| `spikes/` | 32 research spikes recording what was tested and the measured findings |
| `tests/` | Contract and conformance tests |

Adapter behaviour is pinned by `*_CONTRACT.md` files kept beside the code they constrain.

Paths under `_work/` that appear in spike findings refer to local evidence (renders, logs and
receipts). They are regenerated by the spike scripts and are not published.

## Sample media is not included

The figure asset and the timecode overlay typeface used in development are licensed for internal
evaluation only and are **not cleared for redistribution**. Every rendered frame and clip has
therefore been withheld from this repository and removed from its history. The code, contracts and
findings are complete; only the imagery is absent.

## Licence

Apache-2.0. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
