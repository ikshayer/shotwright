# Contract — the job record becomes an append-only journal (invariant 1, invariant 3, FR-27)

Written by the orchestrator. Implementation and tests come from **different agents working
in parallel from this file**, neither reading the other's output. Where they disagree, this
file decides and the disagreement is reported, never patched away.

## Why, in one paragraph

A job record could be read back **empty**. `JobRunner.cancel` writes
`state/jobs/<job_id>.json` on the caller's thread while the worker writes the same file
through `JobQueue._transition`. Making writes atomic (now on `main`) stopped the
corruption but could not make the overwrite *succeed*: `ATOMIC_WRITE_CONTRACT.md`
Amendment 2 measured that on this machine rename-over-an-open-file is refused whatever
share mode the reader uses, and `MoveFileExW` and `ReplaceFileW` fail identically. So the
overwrite itself is the problem.

**Everything else the store writes is already per-version and append-only** under
invariant 3, so it is never replaced and never contends. `state/jobs/<job_id>.json` is the
one hot exception — rewritten on every transition, and precisely the file that was read
empty. This contract removes the exception rather than excepting it.

## The design

**One line per transition, appended, never overwritten.** `state/jobs/<job_id>.jsonl`.

- **Each line is a complete `Job` snapshot**, not a delta. Replaying deltas invites
  divergence between what happened and what is reconstructed; a full snapshot per line
  makes "read the last one" trivially correct. A `Job` is small and a job sees on the order
  of five to twenty transitions, retries included.
- **Appends go through the containment helper**, so `ProjectRoot` gains an append:

  ```python
  ProjectRoot.append_line(relative: str, text: str) -> Path
  ```

  It opens for append, writes one line terminated by `\n`, and closes. It resolves through
  the existing containment check with unchanged semantics. The repository already uses this
  shape — the adapters write `job.jsonl` per attempt — so this is a pattern being adopted,
  not invented.
- **This pattern already exists here. Read `orchestrator/adapters/comfyui/runner.py` and
  `orchestrator/adapters/postprofile/runner.py` for how they write `job.jsonl`** and stay
  consistent with it where it makes sense.

### Reading, and the rule that actually matters

A reader parses lines in order and must tolerate a **partial or unparseable final line**:
a crash or an interrupted append can leave one, and it is not corruption. Ignore it.

Then the state is resolved by **precedence, not by position**:

> Replay the entries in order. The reported state is the **first terminal state** reached
> (`completed`, `failed`, `cancelled`); if none has been reached, it is the **last**
> non-terminal state (`queued`, `running`).

This is the semantic point of the whole change, so be clear why: the original defect was a
cancel racing a completion. With a journal both entries survive, and "last line wins" would
make the outcome depend on thread scheduling. First-terminal-wins is deterministic and
right in both directions — cancel before the worker finished reports `cancelled`, and a
worker that finished before the cancel arrived reports `completed`. **Later entries are
retained** (append-only; nothing is deleted) but do not change the reported state.

The vocabulary is `queued`, `running`, `completed`, `failed`, `cancelled`, as
`JobQueue._transition` already uses. Do not invent a sixth.

### Unsupported old `.json` job records

Old `state/jobs/<job_id>.json` records are no longer read. Discovery (`report_jobs`,
`reconcile_project`, and shot-protection scans) enumerates top-level `state/jobs/*.json`
alongside `state/jobs/*.jsonl` (excluding `state/jobs/requests/*.json`), and `read_job`
raises `JobJournalError` when a `<job_id>.json` record exists without a `.jsonl` journal,
naming the file and stating that the old format is no longer supported.

## What to change

- `ProjectRoot.append_line` in `orchestrator/platform/containment.py`.
- A journal owner in `orchestrator/jobs/` — the format, the append, and the precedence
  rule live in **one** place. Every writer and reader goes through it. The platform layer
  provides a contained append and knows nothing about job semantics.
- Migrate the writers: `JobQueue._transition`, `JobQueue._persist`, `JobRunner.cancel`,
  and `_persist_job` in `orchestrator/service/runner.py`.
- Migrate the readers: `JobRunner.cancel`'s load, and `report_jobs` in
  `orchestrator/api/app.py`.

`resolve`, `make_dir`, `write_bytes`, `write_text` and `write_with` keep their current
behaviour. The atomic write stays exactly as merged; it remains correct for the rare
genuine overwrite.

## Prove the append, do not assume it

An append of a short line is *usually* atomic, and "usually" is how this project has been
burned twice already. Amendment 1 of the atomic contract asserted a Windows mechanism that
Amendment 2 then measured to be false.

**Demonstrate, on this machine:** two threads appending concurrently to one journal for
enough iterations that interleaving would show, and a reader that must always resolve a
valid state. Report the measured result, not a citation. If appends can interleave within a
line, say so plainly — that is a finding, and it changes the design rather than being
worked around quietly.

## Test rules

- No GPU, Blender, ComfyUI, FFmpeg or network.
- **The regression test is the original defect:** a cancel concurrent with a worker
  transition, where the resolved state is always valid and never empty, and the artifact of
  the race is deterministic rather than schedule-dependent.
- Required cases: a partial final line is ignored rather than failing a read; first
  terminal state wins over a later terminal entry; a later non-terminal entry does not
  resurrect a terminal job; an old `<job_id>.json` record is refused with
  `JobJournalError` through both `read_job` and discovery (`report_jobs` and
  `reconcile_project`), while `state/jobs/requests/*.json` keeps working; a path
  escaping the root is refused by `append_line` exactly as the write methods refuse it.
- Assert the journal is **append-only**: an earlier entry is still present and byte-identical
  after later ones are appended.

## Verification

```
D:\Work\video_pipeline\.venv\Scripts\python.exe -m pytest -o addopts="" -q
D:\Work\video_pipeline\.venv\Scripts\python.exe -m ruff check orchestrator/ tests/ --output-format=concise
```

Baseline on `main`: **1181 passed, 29 skipped**, ruff clean, about 142 s. Every existing
test must keep passing; the queue, the runner, the API and the lease all touch job records.

Once this lands, the parked integration conformance branch `e73438c` — whose single failure
is the torn read this removes — is expected to go green. The parent confirms that; do not
test or merge that branch yourself.

## Amendment 1 — adjudication, and two measured findings

The implementer and the independent test author **agreed on the first combination**:
**1195 passed, 29 skipped**, ruff clean, 139.85 s against a ~142 s baseline. All fourteen
independently authored journal cases pass against an implementation their author never saw.
That had not happened once in the preceding seven rounds, and it is what a settled contract
looks like.

Two findings came out of the measurement this contract demanded, and both correct it.

### Appends are NOT atomic under concurrency — measured here

The contract said to prove the append rather than assume it, because "an append of a short
line is usually atomic" was the same species of claim that Amendment 1 of the atomic
contract got wrong. It was right to insist. Two threads, 10,000 records each, lines of
243–247 bytes, on this machine:

- **Plain concurrent `open("a")`: 19,766 physical lines instead of 20,001, including 272
  blank lines.** No record was split internally, but **appends were lost**.
- With a process-wide lock: 20,001 complete lines, no blank or invalid lines, and no reader
  errors across 905 resolutions.

So the premise behind choosing Option 1 — that append-only removes the need for writer
coordination — **is false.** Append-only removes the *rename*, which is what Windows
refused, but concurrent appends still need a lock.

**Binding:** the contained append serialises writers with a process-wide lock. This is not
a weakening of Option 1; it is Option 1 plus the coordination Option 2 would have needed
anyway, and it keeps the property that mattered — no overwrite, so nothing to tear and
nothing for Windows to refuse.

**Recorded limit at that time:** that lock coordinated threads **in one process only**.
Amendment 3 below replaces this limit with a per-job process-shared lock for job journal
writers and restart reconciliation. Other project stores retain their own concurrency
contract.

### Crash-then-resume was unresolved; requirement is now implemented

The contract said a partial final line is tolerable and must be ignored on read. That is
true but incomplete, and the implementer found what it leaves out: a later append **joins
onto** the unterminated fragment, losing that transition, and a further append turns the
damaged text into an invalid **interior** line, which then raises `JobJournalError`. So
tolerating a torn tail on read is not enough — a *writer* resuming after a crash has to
deal with it.

**Binding:**

- A writer must **seal an unterminated tail before appending**: if the journal does not end
  with `\n`, write one first, so the fragment becomes its own line instead of merging with
  the next record.
- Readers therefore **skip any unparseable line, not only the final one** — a crash
  legitimately produces an unparseable interior line, so that is damage to be stepped over,
  not a reason to fail the read. A skipped line must be **surfaced**, not swallowed: the
  reader reports that it happened, because invariant "never swallow an error" still applies
  and a damaged journal is something an operator should learn about.
- If `.jsonl` exists but contains **no complete snapshot**, `read_job` fails loudly with
  `JobJournalError` (there is no fallback to a legacy `.json` record).

This requirement is implemented: `ProjectRoot.append_line` seals an unterminated tail, and
`read_job` logs and skips malformed lines and raises `JobJournalError` when a journal
contains no complete snapshot. The torn-tail tests in `tests/jobs` cover these cases.

### Two concurrent terminal appends: the race is real and that is correct

Also raised: with first-terminal-wins, which of two simultaneous terminal entries lands
first is schedule-dependent. That is fine, and worth stating so nobody "fixes" it. If a
cancel and a completion genuinely race, **either outcome is legitimate** — the operator
cancelled at the moment the work finished. What must be deterministic is that **reading the
journal always yields the same answer**, which first-terminal-wins gives, and which the
test author pinned by forcing both orders explicitly.

### Ratified

- `orchestrator/jobs/journal.py` owns serialisation, reading and resolution, and the
  precedence rule has exactly one implementation.
- Old `<job_id>.json` records are no longer read; discovery enumerates top-level `*.jsonl`
  and `*.json` (de-duplicated using the host's path-case rules, which correctly accounts
  for Windows case-insensitivity) so an unsupported `<job_id>.json` without a `.jsonl`
  journal surfaces as `JobJournalError` instead of being silently skipped.
- `append_line` must **reject text containing a newline**, as the test author asked: a
  literal newline would silently break the one-line-per-record invariant.

### Historical integration note: runner.py was absent from main

Both agents were told to migrate `JobRunner.cancel` and `_persist_job` in
`orchestrator/service/runner.py`. **That file is not on `main`;** it exists only on the
parked integration branch `e73438c`. So neither agent could migrate the cancel-side writer,
and the test author could not exercise the original cancel-versus-worker regression at all —
it substituted a `JobQueue._transition` call and said so plainly.

That was a historical branch-integration note: at the time, `runner.py` was absent from
`main`. The current `feature/prop-generation` branch includes it, and Amendment 3 below
supersedes the earlier coverage limitation.

## Amendment 2 — a recorded failure is reported over a completion or a cancel

This amends the ratified precedence rule above. It was found by reading the records of a
real pipeline run, not by a test.

### What was wrong

First-terminal-wins reported `completed` for a journal holding `completed` then `failed`. A
run that rendered and then failed reported success. Two things made that worse than it
sounds: the Phase 1 acceptance shot is judged by these records, and the suppressed entry is
the only one carrying a diagnosis.

### The rule now

> Replay the entries in order and resolve the first terminal state as before. **Then, if any
> entry is `failed`, report the first `failed` snapshot instead.** Later non-terminal entries
> still never resurrect a terminal job.

The failing **snapshot** is reported, not merely its state, so the record keeps the error
kind, message, origin and traceback.

### Why this does not reopen the race the original rule settled

The ratified reason for first-terminal-wins is a **cancel racing a completion**, where
either answer is legitimate because the operator cancelled as the work finished. That
argument covers `cancelled` against `completed` and is untouched: **`completed` then
`cancelled` still reports `completed`**, and `cancelled` then `completed` still reports
`cancelled`. This is deliberately *not* a severity ordering, which the contract forbids.

The argument never covered a failure. Nothing concurrent produces a failure that is safe to
discard, and the two suppressed cases are both ones an operator has to see:

- **`completed` then `failed`** — the success claim no longer holds.
- **`cancelled` then `failed`** — teardown after the cancel failed, in practice a lease that
  could not be released. This was the worst case: the GPU stays held with nothing in the
  record saying so. An independent review found it; the first version of this amendment
  covered only `completed`, on the argument that only `completed` promises an artifact.
  That argument was too narrow — `cancelled` implies an orderly teardown, which is also
  falsifiable.

A failure *caused* by a cancel is reported by the queue as `cancelled`, not `failed`, so a
`failed` entry after a cancel is new information rather than an echo of the cancel.

**Determinism is preserved:** the *first* `failed` entry is chosen, so resolution remains a
function of the journal's bytes however many failures it holds, which is what the contract
actually requires.

### One claim corrected

The first version of this reasoning said a job that completed and then failed "has no
output". That is not always true: result registration can fail after a valid artifact was
written. The accurate statement is narrower — **the job did not succeed as a whole**, and an
artifact may exist but be unregistered. The reported state must not claim success either way.

### Known limitation, not fixed here

Resolution picks **one snapshot**, and a snapshot is a point-in-time record. `JobRunner.cancel`
appends a `cancelled` entry while the worker is still running, built from the last record it
read, so that entry wins and its `lease_holder_pid` keeps naming a holder the queue has since
released. Reporting `state` from one snapshot and other fields from another would be a
different contract — a merge rather than a selection — and is not attempted here.

**Consequence to be aware of when reading records: on a cancelled job, trust `state`, and
treat `lease_holder_pid` as of the moment of cancellation rather than as current.**

## Amendment 3 - process ownership and restart reconciliation

Every new `Job` snapshot records `owner_pid` and `owner_create_time` for the orchestrator
process that submitted it. `lease_holder_pid` remains the GPU worker identity and is not
used as the job owner. The two optional owner fields preserve compatibility with older
snapshots; a missing or invalid identity is ambiguous and must never be treated as dead.

Liveness checks compare the recorded PID and process creation time with the current process
identity. Missing or malformed job-owner identity, access denied, and any other uncertainty
are ambiguous. A PID reused by a new process has a different creation time and is classified
dead for the recorded owner. A live matching identity is protected. This lets independent
CLI service processes share a project without one process failing another process's queued
or running work. Legacy GPU lease records without creation time use the stricter lease rule
below: reclaim only when the process API proves the recorded PID is absent.

`append_job` and reconciliation use a stable, project-local per-job OS lock at
`state/jobs/<job_id>.lock`. Reconciliation reads the latest snapshot again while holding
that lock. It changes only `queued` or `running` jobs with a provably dead recorded owner
to terminal `failed`, with `WORKER_UNREACHABLE` and a diagnostic naming the owner. It then
replays the same terminal persistence hook used by the runner: Shot lifecycle failure,
audio-review report, H3 receipt, take receipt, or prop discard/receipt as applicable.
The structured `reconcile_jobs` response lists failed jobs and separately lists live or
ambiguous jobs it protected.

Reconciliation runs only when a caller may change the project: on the explicit
`reconcile_jobs` operation, and once per process before the first mutating operation on a
project. Reads, including `report_jobs`, never reconcile. Over HTTP a read needs no
loopback token, so a read that reconciled would let any local page fail jobs, move Shots
and delete runtimes. The HTTP surface runs reconciliation in a worker thread, off the
event loop.

Before a new job's first journal snapshot, its typed adapter request is saved under
`state/jobs/requests/<job_id>.json` through `ProjectRoot`. This supplies the original
version-bound request to the per-kind terminal hook after process death. It is not a
second source of truth for job state and is not enumerated as a job record.

Adapters that create per-process runtimes mark each `runtime/trellis-*` or
`runtime/comfyui-*` directory with the orchestrator and child process identities. Cleanup
removes a marked runtime only after every recorded process is proven dead. Missing or
uncertain owner data, a live owner, and an unconfirmed worker startup preserve the
directory. Recursive removal uses contained project paths and treats symlinks and
junctions as leaf entries; it never follows them. The stable `jobs/gpu_lease.lock` remains
in place. A stale GPU lease record is removed only when its heartbeat is expired and its
recorded PID plus creation time prove its owner dead; legacy records without creation time
are reclaimed only when the PID is absent.

### Finding 3 - persist success before journalling `completed`

GPU job success persistence now runs after the GPU lease is released and before the queue
appends `completed`. CPU success persistence also precedes its completion snapshot. If
success persistence fails, the job is terminally failed and the existing per-kind terminal
hook runs. This keeps the journal's meaning of `completed` intact and closes the crash
window without adding a completed-job repair state or changing terminal precedence.

The same rule holds for failure. The runner calls `JobQueue.run` with
`journal_terminal=False`, writes the per-kind terminal receipts and Shot lifecycle change,
and only then journals `failed` or `cancelled`. Reconciliation replays only `queued` and
`running` jobs, so a terminal entry journalled first would leave a crash before the
receipt permanently unrepaired. A crash after the receipt and before the journal entry
leaves the job `running`; reconciliation replays the hook, which returns the existing
receipt.

`JobRunner.cancel` changes the journal only for a job pending or active in that runner.
For a nonterminal job absent from both sets, it checks the recorded `owner_pid` and
`owner_create_time` and writes nothing. An alive or ambiguous owner with both identity
fields recorded produces HTTP 409 with the owning PID and an instruction to cancel through
that process or wait. A job without a complete owner identity may be force-recovered only
after the creator confirms that the owner stopped; that confirmation is the only evidence.
A dead recorded owner produces HTTP 409 and an instruction to run `reconcile_jobs`, which
persists recovery receipts before marking the job failed. If recovery for an untracked
self-owned job fails, cancel returns HTTP 409 with the failure message and leaves the job
nonterminal.

Active cancellation follows the same ordering. `JobRunner.cancel` records the in-memory
cancellation request but does not append a terminal snapshot for any active job. The
worker's failure path writes its terminal receipts and Shot lifecycle hook before it
journals `cancelled`. A pending job with no terminal receipt owed because it never started
may be journalled `cancelled` immediately. A pending audio-review job still owes its
project report, so its dispatcher writes that report before journalling cancellation. If
the report write fails, the failure is logged and included in the cancelled snapshot's
`error_kind` and `error_message`. If the terminal journal append fails, the failure is
logged and the job remains nonterminal for later reconciliation. The cancel API may return
a job's current nonterminal state with `cancellation_requested: true` while an active
worker is stopping or a pending audio-review report is being written.

During reconciliation, a dead Shot job's lifecycle failure is skipped when another
nonterminal job with a live or ambiguous owner is bound to the same Episode and Shot. If
both saved requests carry a `record_version`, it must match; when the other request is
missing or malformed, the version is unknown and the matching job fields are protected
conservatively. Its receipts are still recovered and the dead job is still journalled
failed; the response records the skipped Shot transition and the protecting job ids. This
check runs while the dead job's per-job lock is held, but it does not lock every other job
record, so a submission racing the scan can still be missed. The check is best-effort
against that race.

If reading or restoring a recovery request, a terminal hook, or a hook's secondary
persistence note reports failure, reconciliation does not append a terminal job snapshot.
It keeps the job nonterminal (`running` when that state can be appended), logs and returns
the recovery failure, and tries again on the next reconciliation. A permanently malformed
recovery request is therefore reported on every run until it is repaired. Recovery hooks
must be replay-safe: H3 and existing audio-review reports are returned without replacement;
take and Stable Audio receipts return an existing terminal receipt or repair a partial
registration; prop hooks return existing receipts; and the Shot transition changes only a
matching `building` version, so an already-failed Shot is left alone.

### Amendment 3 follow-up — untracked self-owned and legacy jobs

A nonterminal job is recoverable by reconciliation when its recorded `(owner_pid,
owner_create_time)` exactly matches this `JobRunner`'s process identity and the runner is
not tracking the job in `_pending`, `_active`, `_finalizing` or `_submitting`. Such a job
cannot still be executing in this runner; it is reported in `failed_jobs` with
`owner_status: "untracked_self"` and uses the same per-job lock, saved-request restoration,
receipt/hook replay and `recovery_failed` behavior as a dead-owner job. `cancel` performs
that same single-job recovery for an untracked self-owned job and returns the resulting
`failed` snapshot. A terminal hook or journal failure still follows the recovery-failure
rules above.

Submission reserves its job key in `_submitting` under the runner condition before writing
the recovery request or first journal entry. The reservation remains until the job is
enqueued (or synchronously cancelled during shutdown), closing the journal-to-enqueue gap
from both reconciliation and cancellation. Dispatch also changes pending to active under
that same condition. Completion waits include `_submitting`: `wait` waits for its key, and
`drain`, `close`, and the ordinary part of `shutdown` wait for every reservation. Every
reservation is removed and notifies waiters in a `finally`, including failed journal
writes.

Shutdown establishes its deadline before requesting cancellation. Waiting for a submission
reservation and appending a queued cancellation are both bounded by that deadline. A
shutdown cancellation retries the per-job OS lock nonblockingly; it never appends without
holding that lock. If the deadline expires, the journal remains nonterminal and the job id
is returned as unconfirmed. For a queued job, the runner removes the timed-out job from its
in-memory tracking so it cannot start after shutdown. The next reconciliation can recover
it as `untracked_self` while the creating process is still alive, or as a dead-owner job
after that process exits; in both cases recovery takes the same per-job lock, replays its
saved request and terminal hook, and then appends the failed snapshot. A normal, non-shutdown
`cancel` still waits for the per-job lock as before.

Jobs with missing or otherwise ambiguous owner identity remain protected automatically.
The creator-only, one-job `force_recover_job` operation accepts only legacy jobs where
`owner_pid` or `owner_create_time` is missing, and requires
`confirm_owner_stopped: true`. For these legacy jobs, the creator's confirmation is the
only evidence that the owner stopped. The per-job OS lock only prevents recovery from
overlapping a journal write; a free lock does not prove that a worker stopped. Jobs with
both owner fields recorded are refused even when the process API cannot verify liveness. A
dead recorded owner must be handled by `reconcile_jobs`; a live or ambiguous recorded
owner must be cancelled through its process or left alone. Force recovery also refuses
terminal jobs and jobs pending/active/finalizing/submitting in this runner. It takes the
per-job lock without waiting, re-reads the job and owner identity, then uses the same
recovery path. If the legacy job has no saved recovery request, it records that no receipts
could be replayed and still journals the job failed; it never invents receipts. Malformed
or unreadable saved requests and hook failures keep the job nonterminal and are reported for
retry. Reconciliation's automatic protection for ambiguous owners is unchanged.
