# Contract — observable progress and job lifetime

This contract replaces the former positive-throughput-floor and startup-watchdog proposal.
It applies to adapter work coordinated through `JobQueue` and `JobRunner`.

## Required behavior

- A job continues until its worker completes or the AI cancels it. Do not stop a job based
  on elapsed time, low progress rate, silence, or a startup allowance.
- Report actual progress, current phase, elapsed time, and GPU lease seconds used. These are
  observations for the AI, not enforcement thresholds.
- Retain resource admission checks for free RAM, disk and VRAM, the GPU lease, and detection
  of an owned worker process that has exited. Real resource exhaustion and a dead process
  may end a job; a foreign process is not killed.
- Preserve transient-error retry-with-backoff and its sane retry count. Do not derive retry
  ceilings from GPU minutes or elapsed time.
- A cancellation request remains distinct from failure. Cleanup must quiesce the adapter
  attempt and prevent late writes or submissions before the lease is released.

Historical cold-start and generation measurements remain in the PRD and spike findings.
They describe observed work and do not establish a job cutoff.
