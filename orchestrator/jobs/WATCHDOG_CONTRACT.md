# Contract — observable job progress and duration

## Job lifetime

A submitted job remains queued or running until its worker finishes, the caller cancels
it, a real resource precondition fails, or an owned worker process exits unexpectedly.
Progress and elapsed time are reported for the caller's decisions; they do not decide
whether the worker is healthy or stop it.

The queue records actual GPU lease time in `Job.resource_metrics["gpu_seconds"]`.
`wait_for_job` and `report_jobs` expose progress, current phase, elapsed seconds, and
resource warnings. `current_phase` records the queue lifecycle or a phase reported by the
adapter. Progress stays within `[0, 1]` and is a measurement of completed work where the
adapter can provide one; the queue does not synthesize progress.

## Admission and failure handling

Before a job starts, admission checks free host RAM, free project-volume disk space,
available VRAM, and foreign GPU use as applicable. Free disk below the configured hard
minimum refuses admission. Low free disk and large project size are warnings on the job.
The GPU lease continues to serialize GPU work, and process supervision confirms that
owned processes have stopped before releasing resources.

Retryable failures use the attempt limits and backoff in the closed `RetryPolicy` for
that failure kind. The queue does not add a per-shot attempt cap.

## Settings compatibility

Legacy `[budget]` and worker timing keys are ignored when settings are loaded. The
loader emits one deprecation warning listing the ignored keys; setup defaults no longer
write them. The configured `resources.min_free_disk_gb` remains the hard disk admission
threshold.
