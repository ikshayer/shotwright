# Contract â€” agy audio/video review adapter

This contract implements the creator-approved 2026-12-14 design. agy is an external,
account-backed reviewer. After explicit consent it uploads the staged WAV and, in joint
mode, still frames to Google. Setup and readiness may execute agy --help only; they do
not sign in, submit prompts, inspect account usage, or test quota.

## Settings and setup

Settings.agy_review maps to [agy_review]: executable: str = "agy" (bare names
resolve on PATH), model: str = "gemini-4-hydrogen-high", positive integer
timeout_sec: int = 1800, and upload_consent: bool = False. Consent is explicit and
persisted; neither a found executable nor --accept-found implies consent.

The optional agy_review stage follows the qwen_review skip/wizard pattern. It is found
only when the configured executable resolves and [resolved_executable, "--help"] exits
zero within a short bound. It is ready only when found and upload consent is true. The
interactive wizard explains plainly that review media is uploaded to Google through the
creator's agy sign-in, results are not reproducible, and quota is limited. The
non-interactive option is --accept-agy-upload-consent (also accepted explicitly in an
answers file as accept_agy_upload_consent = true). --accept-found alone is not consent.
Setup cannot detect sign-in or quota.

setup_status and manifest generation may run the same bounded --help probe so call-time
selection reflects executable usability. This is the sole process-probe exception to the
otherwise read-only status contract. It never runs a prompt or quota query.

## Selection and jobs

AudioReviewRequest.backend is auto | agy | qwen, default auto. The route requires ffmpeg
(all-of) and at least one review stage (any-of), using generic manifest/MCP metadata. At
submission, recheck readiness: auto chooses ready agy first, then ready Qwen; if neither
is ready, use the existing backend-not-ready error. Explicit selection refuses when its
stage is not ready. Failed agy jobs never fall back. Records name the backend and, for
auto, the readiness reason.

Qwen remains the existing GPU AdapterKind.AUDIO_REVIEW. agy uses a CPU-classified
AdapterKind.AGY_AUDIO_REVIEW, never acquires the production GPU lease/slot, and has one
attempt with no automatic retry. A stable contained process-wide lock under repository
application data serializes agy invocations across project queues; retain its lock inode.
Cancellation/timeout may kill only the process tree started by that job.

Quota exhaustion maps to existing retryable JobErrorKind.PROVIDER_RATE_LIMIT to preserve
the closed shared enumeration. The error message and review record identify
review_backend_quota_exhausted, preserve agy's reset text, and record retryable=true. The
caller can explicitly resubmit with backend="qwen".

## Target and staging

Requested offsets and coverage are relative to the media presentation start, using the
container start time as the origin (zero when unavailable). Normalize stream and packet
PTS to that origin before intersecting the request; FFmpeg seek positions and trims use
the same clip-relative timeline.

Reverify the target receipt/hash immediately before staging. Existing target, rights,
stream and mode checks remain. Qwen keeps its current interval limit; agy refuses
intervals over 1800 seconds before invocation.

Create a fresh contained directory at the repository-root Qwen input staging location,
_work/qwen_review_inputs/<audio_review_id>/. All writes, including FFmpeg output,
prompt.md, and agy.log, pass through ProjectRoot. It contains only:

- One time-aligned WAV spanning the full requested interval (never windows), PCM at the
  source sample rate capped at 48 kHz, retaining source channels. Sample zero maps to
  start_sec. Fill leading and trailing gaps with digital silence. Preserve source audio
  bounds intersected with the requested interval as staged-media evidence, never as
  completed review coverage. Missing audio or no overlap is a typed failure.
- In joint mode, PNG frames at native width capped at 640 px with aspect ratio preserved.
  Staged picture coverage is derived only from successfully staged frame sample buckets,
  clipped to known video bounds; no staged frames is a typed failure.
  Up to 120 s, sample each second's midpoint; over 120 s, take at most 120 even bucket
  midpoints. Names encode clip time, e.g. frame_t0013.5s.png.
- prompt.md and the required in-directory agy.log.

Record staged WAV/frame SHA-256 values and target frame times. Remove staging on all
terminal paths; cleanup failure is visible and fails an otherwise successful job.

## Prompt, execution, and parsing

The adapter owns a fixed versioned prompt template. It identifies the requested interval,
names each staged frame's clip time, and labels padded-silence spans so they are not
described as digital silence in the artificial-sound critique. It says ?do not modify or
create files?, includes the creator brief verbatim, and asks for JSON only in the specified
schema. Current template: agy-review-v2. Agy timestamps are relative to the staged clip;
the adapter adds start_sec. Expected events stay out of the prompt and are compared after
parsing. Audio mode omits all picture keys.

Schema: sound_events [{start_s, end_s, description, relative_loudness}]; joint mode also
has picture [{start_s, end_s, description}], on_screen_text [{time_s, text}],
sound_picture_links [string], artificial_sounds [{time_s, description, why}], and
all modes have overall_summary: string.

Invoke with an argv list and cwd=staging dir using the command shape
`agy --model <model> --sandbox --disable-slash-commands --log-file <log>`. Send the prompt
only on stdin; do not pass it as an argument. These flags must be confirmed by agy --help.
Never use a shell string. Enforce timeout_sec, drain stdout/stderr
while retaining bounded text, and terminate only the owned process tree on timeout/cancel.
After reacquiring the project lock, atomically arbitrate cancellation and claim the job
runner's finalizing state before writing the immutable review record. A winning cancellation
persists a cancelled review; once finalizing is claimed, later cancel requests cannot change
the job to cancelled.

Extract the first outermost JSON object even when stdout has surrounding prose. Validate
required keys, finite numeric times, ordered intervals, text values, and string-or-finite
number relative loudness with strict Pydantic models. Unknown/malformed JSON on exit 0
persists an unparsed record with bounded raw stdout; it is not a job exception.
Nonzero exits are typed job failures, with quota parsed first; provider/client and
authentication rejections map to PROVIDER_HTTP_4XX, while malformed invocation and
otherwise unclassified nonzero exits map to INTERNAL. Add start_sec to every returned time.
Keep out-of-range values and mark affected items outside_interval=true.

`input_coverage` describes media reviewed by agy, not media preparation. It remains wholly
uncovered for failed, cancelled, and unparsed records. A schema-valid result marks the full
requested audio interval reviewed; in joint mode, reviewed frame coverage is the staged
frame sample coverage. Source audio bounds and prepared frame buckets remain under
`agy_provenance.staged_input_coverage`.

Provenance records include resolved agy executable path, model, exit code, duration,
prompt template version and instantiated prompt SHA-256, WAV/frame hashes, frame times,
and bounded stdout/stderr relevant to failure diagnosis.

## Expected events and trust
Events shorter than 0.35 s or missing an end use a 0.35 s span; events longer than 2 s are sustained, and all timing thresholds are inclusive. A sustained expected event matches a heard onset within 1 s or a sustained heard span fully inside its bounds with 0.25 s tolerance; a point-like expected event matches a sustained heard event only within 0.35 s of onset, while two point-like events match within 0.35 s of onset or by span overlap with 0.25 s tolerance.

matched contains one closest-onset heard event per expected cue (expected_label, expected_start_sec, agy_start_sec, agy_description), and matched_count counts those cues; heard_not_expected keeps full unmatched heard events, while expected_not_heard groups unmatched start times as label_stem, count, and times_sec after trailing digits and underscores are stripped.

possible_invented_voice flags voice-like descriptions unless a matching expected label is also voice-like; expected_not_heard is not evidence of absence and must be checked by measurement. With expected_events omitted or empty, comparison is null and comparison_reason is "No expected events were supplied." For Qwen, comparison is null and comparison_reason says expected-event comparison is agy-only.
Every agy record carries this policy string: â€œTrust agy for sound timing and its realism
critique; verify sound identity and every picture claim, especially on-screen text and
numbers, because a misread can change the story.â€ Reliability is sound timing=high and
identity=verify; artificial-sound realism=high; picture, on-screen text and sound/picture
links=verify. The on-screen-text note says to check text and numbers first. Results remain
advisory and never approve a version.

## Record compatibility and limits

The source of truth remains immutable audio_reviews/<id>.json, written through the project
ProjectRoot. get_audio_review exposes backend, auto-selection reason, parsed
result/comparison or unparsed raw text, trust policy, and provenance. list_audio_reviews
adds backend. Legacy Qwen records remain readable; new Qwen records add backend: qwen
and preserve their existing window/report shape. Agy records use backend: agy and
comparison: null when no comparison is possible.

Readiness cannot establish agy sign-in, service availability, quota, semantic accuracy,
or reproducibility. agy cannot accept MP4; the adapter supplies a separate WAV and joint
mode stills. Measured latency is about 3.5 min for 30 s and 7 min for 3 min, not an SLA.
## Public Python seams for independent tests

The pure module orchestrator.adapters.agy.core exports these functions:

- plan_frame_times(duration_seconds: float) -> list[float]. Values are clip-relative
  midpoint sample times, ascending, with the 120-second density boundary described above.
- build_prompt(*, mode: str, duration_seconds: float, brief: str,
  frame_times: Sequence[float], padding_spans: Sequence[tuple[float, float]] = ()) -> str.
  This is the instantiated versioned prompt.
- extract_json_object(stdout: str) -> dict[str, object] | None. None means no outer JSON
  object could be extracted; this is an unparsed result, not an exception.
- validate_result(value: object, *, mode: str) -> dict[str, object]. Invalid schema raises
  a dedicated AgyResultError; audio mode rejects picture keys.
- translate_times(result: dict[str, object], *, start_sec: float,
  duration_sec: float) -> dict[str, object]. It copies data, adds the target offset, and
  marks each out-of-interval timed item without clamping.
- compare_expected_events(sound_events: Sequence[dict[str, object]],
  expected_events: Sequence[dict[str, object]] | None, *, cancel: Callable[[], bool] | None = None)
  -> dict[str, object] | None. None means no expected list was supplied; callers add the
  human-readable comparison reason. A true cancellation callback stops comparison.

AgyAudioReviewAdapter is constructed as AgyAudioReviewAdapter(root, settings,
backend=None, repository_root=None) and exposes invoke(request, job, *, queue,
cancel=None), matching the queued adapter integration seam. The optional backend is a
fakeable process/media backend used only for tests; production defaults to owned FFmpeg
and agy subprocesses. The adapter receives payload {audio_review_id, snapshot}, where the
snapshot has backend (selected), requested_backend, backend_selection_reason, target receipt/source identity, mode,
brief, interval, and expected_events.

Every subprocess uses an owned-process helper that returns its exit code and bounded
stdout/stderr. The stage help probe is separately injectable for deterministic setup
checks. Tests use fakes and temporary ProjectRoots; they never need agy inference.

The agy process backend protocol is:

backend.run(command: Sequence[str], *, cwd: Path, stdin_text: str,
            timeout_sec: int, cancel: Callable[[], bool] | None) -> CommandOutcome

CommandOutcome has exit_code: int | None, stdout: str, stderr: str,
duration_seconds: float, timed_out: bool = False, and cancelled: bool = False.
Production implements it with a bounded, owned process tree; tests inject it to avoid
calling agy. FFmpeg probing and staging remain real bounded FFmpeg subprocesses over
synthetic media fixtures.

A backend-not-ready submission is a request/startup failure before job creation, not a
JobError. Map it through the existing API setup-unavailable response shape (HTTP 503,
stable audio-review-backend-not-ready code), with the unavailable stage reason and
next_step; it has no retry policy.

- resolve_agy_executable(executable: str) -> Path | None. It resolves a configured path or
  bare PATH command to an absolute executable path without launching it; the setup stage
  then runs its separate bounded --help probe.

The setup module exports probe_agy_help(executable: Path, *, timeout_sec: float = 10)
-> tuple[bool, str]. It is the deterministic setup/status seam: only run
[resolved_path, "--help"] with a bounded no-shell subprocess, returning success plus a
short diagnostic; never return account or credential content.

A valid parsed agy response is stored at the record's top level using the same JSON keys
as the prompt: sound_events, artificial_sounds, overall_summary, and, in joint mode,
picture, on_screen_text, sound_picture_links. There is no nested analysis/result wrapper.
The top-level reliability object has sound_events={timing: high, identity: verify},
artificial_sounds=high, picture=verify, on_screen_text=verify, and
sound_picture_links=verify; on_screen_text_note says to check text and numbers first.
The top-level policy, comparison, comparison_reason, and comparison_guidance fields are
also exposed by get_audio_review. For unparsed results, the agy provenance retains
bounded raw_stdout and raw_stderr instead of parsed result keys.

The top-level agy_provenance object contains executable_path, model, exit_code,
duration_seconds, prompt_template_version, prompt_template_sha256, prompt_sha256,
staged_audio_sha256, frames (each with filename, time_s, sha256), and bounded raw_stdout
and raw_stderr. The staging directory itself is deleted and is not exposed as a usable
file link.
