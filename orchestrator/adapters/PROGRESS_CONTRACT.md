# Contract — job progress and Blender scene assembly

## Job observations

Job progress is informational. Adapters report completed work when they can measure it;
the queue persists progress and phase changes and exposes elapsed seconds through
`wait_for_job` and `report_jobs`. Elapsed time and a lack of progress do not stop work.
The caller decides whether to continue waiting or cancel.

The queue records actual GPU lease duration in `resource_metrics.gpu_seconds`. Job
admission still checks free RAM, free disk and VRAM as applicable, and GPU work remains
serialized by the lease. Low disk and large project size are reported as warnings.
Retryable failures follow the closed error policy and its bounded retry count.

## Scene assembly and rendering

`build_scene` assembles a shot scene from the current script-built Location, registered
assets, materials, environment, anomaly or figure, and camera. It saves the hash-verified
shot `.blend` and a sidecar receipt as a `scene` output; it does not render frames.
Rendering (`render_preview` or a master render) consumes that saved scene and writes the
corresponding video output.

The scene artifact has the shape `{"schema_version": 1, "plan": <plan>}`. The
`SceneSpec` is `plan["scene"]`, the sole copy of that data. Consumers must read the
artifact written by the producer rather than maintaining a second representation.

For a render, `job.progress` is the number of completed frame files divided by the
planned frame count. Updates are monotone and stay within `[0, 1]`. Resolve frame paths
through `ProjectRoot`; do not infer completion from Blender's stdout. If the adapter
cannot determine progress, report the reason while keeping elapsed time and the current
phase visible to the caller.

## Process and cancellation behavior

The queue does not infer a stall from a long startup or a slow progress rate. Work ends
when its worker completes, the caller cancels it, a real resource precondition fails, or
an owned process exits unexpectedly. Cancellation must stop and confirm the owned
process tree before the lease is released or partial outputs are quarantined. No late
worker callback may publish success after cancellation.

When a contract separates an artifact producer from its consumer, verification covers
the round trip: produce the real artifact, pass it through the real consumer, and check
that the same `SceneSpec` is used.
