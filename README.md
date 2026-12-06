# Shotwright

[![tests](https://github.com/ikshayer/shotwright/actions/workflows/tests.yml/badge.svg)](https://github.com/ikshayer/shotwright/actions/workflows/tests.yml)

Shotwright is a local-first virtual filmmaking backend with creative guidance for horror. It gives an agent tools for scene production, audiovisual generation, and versioned review. The production design supports found footage, analog horror, and conventional cinematic horror, with the creator directing the work.

Blender owns the scene and performance. Local MiniMax H3 is the required audiovisual production stage for captured narrative footage. FilmCraft is the primary editor for picture and sound. Shotwright manages production receipts, job resources, approvals, and portable delivery.

The requirements document and production plan are kept private. The public specification is the set of `*_CONTRACT.md` files beside the code they constrain, together with the conformance tests that enforce them. The orchestrator binds to loopback and requires a token.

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

## Status

Phase 1 was completed under the earlier requirements and scored against its rubric. The scores, the
traceability note and a later gap review are kept in [`docs/history/`](docs/history/). The `spikes/` directory records historical investigations and measured findings. The
current milestone is a 4:3 found-footage elevator pilot, authored in Blender and handed off to FilmCraft.

## Install

Requires Python 3.11+. An NVIDIA GPU is needed for the generation stages; the orchestrator and its
tests run without one.

```bash
python -m venv .venv
.venv/Scripts/pip install -e ".[dev]"   # Linux/macOS: .venv/bin/pip
```

## Use

The CLI exposes one subcommand per API operation, in both `snake_case` and `hyphenated` form:

```bash
shotwright --project-root <dir> health
shotwright --project-root <dir> create-project --help
shotwright --settings settings.toml list-projects
```

Or serve the API and drive it over HTTP or from an MCP client. Make a token once and
keep it in the environment, never on a command line. In PowerShell this stores one in
your user environment without displaying it (open a new terminal afterwards):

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

Never commit the token. Tools are prefixed `pipeline_`. Uploads are CLI-only. The adapter also
serves reference documents as MCP resources, including `shotwright://references/scene-realism`
and the horror craft guidance (`horror-direction`, `cinematography`, `sound-design`,
`preview-review` under the same prefix).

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
| `spikes/` | 31 research spikes recording what was tested and the measured findings |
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
