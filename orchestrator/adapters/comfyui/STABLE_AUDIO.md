# Stable Audio 3 Medium

Stable Audio generates local sound-effect and ambience takes with the owned ComfyUI
0.44.0 runtime. Generation runs as a GPU queued job and produces a Shot-bound WAV Asset
plus an immutable `GenerationRun` receipt. It does not alter Shot status.

## Pinned model files

Provide these exact files at operator-chosen absolute paths. Their SHA-256 and byte size
are checked before the managed ComfyUI worker starts; file presence and size are shown by
`inspect_stable_audio` and `doctor` without hashing.

| Role | File | Bytes | SHA-256 |
|---|---|---:|---|
| Checkpoint | `stable_audio_3_medium.safetensors` | 9,222,116,660 | `48d9c65e290e7bcd5194e0633bfc2424a59ee9683f5c2d58762d997b7d8ce0b5` |
| Text encoder | `t5gemma_b_b_ul2.safetensors` | 1,187,264,003 | `1e1eba25be8872edb0d3c6335c6658fd6388e7b14b60da6e454e404cfcd8150e` |

The pins correspond to Comfy-Org's Stable Audio 3 files at revision
[`75aad8836271cb5a5123fb58304fae5d3bb4b0f9`](https://huggingface.co/Comfy-Org/stable-audio/tree/75aad8836271cb5a5123fb58304fae5d3bb4b0f9).
The orchestrator writes a project-local model-path configuration for these explicit
paths. It refuses ambient ComfyUI model roots.

## Configure and run

Enable the adapter only after the pins are in place and the operator has set positive
resource reservations. The values below are measured starting reservations;
they are admission policy, not model guarantees.

```toml
[stable_audio]
enabled = true
required_vram_gb = 6.5
required_ram_gb = 6
required_disk_gb = 1
max_seconds = 30
checkpoint_path = "E:/AI/pipeline-models/stable-audio/stable_audio_3_medium.safetensors"
text_encoder_path = "E:/AI/pipeline-models/stable-audio/t5gemma_b_b_ul2.safetensors"
```

Every take hashes the pinned weights and boots ComfyUI. A live 5-second take spent about
147 seconds on that (185.75 s wall, 39.0 s generating; spike 33 in
`docs/SPIKE_FINDINGS.md`); that is a measurement, not a time limit. A take wrote 3.5 MB, so
1 GB of disk reservation is ample; RAM is the tight resource, because the checkpoint loads
into host memory. The worker checks the
live `EmptyLatentAudio.seconds` limit before submitting the ComfyUI graph; keep
`max_seconds` at or below that live limit. The final WAV must also fit
`upload.max_audio_bytes`.

Inspect readiness with `shotwright inspect-stable-audio`. Submit a take through
`generate_stable_audio` with `prompt`, `seconds`, an explicit 32-bit-range `seed`, and
the current Shot mutation token as `expected_version`. The CLI waits for completion by
default; its process owns worker cleanup. The job continues until generation completes or
the AI cancels it; progress, phase and elapsed time are available for the AI to decide
whether to wait again.

The generated output is recorded with
`license = "Stability-AI-Community-License-output"` and the Stable Audio 3 Medium model
licence. The recorded license basis allows commercial use below USD 1 million annual
revenue with Stability account registration; see the current terms for your use. Stability
AI's Community License governs use of the model and its outputs; see
the [license overview](https://stability.ai/news-updates/meet-stable-audio-3-the-model-family-built-for-artistic-experimentation-with-open-weight-models)
and [Stable Audio licensing guidance](https://kb.stability.ai/knowledge-base/stable-audio-commerical-and-usage-licensing).
The asset remains a publication blocker until the creator makes and records that rights
decision.
