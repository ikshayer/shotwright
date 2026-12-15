# Shotwright — Claude

**Read `AGENTS.md` first.** It is the shared contract for every agent in this repository:
the non-negotiable invariants, this machine's measured facts, the working rules, the
orchestration rules and how to launch Codex and agy. It is deliberately the only copy —
do not restate its rules here, and if this file and `AGENTS.md` ever disagree,
`AGENTS.md` wins.

What follows is Claude-specific, and additional to it.

## Who does what when Claude Code drives

- **Opus (main session)** — design, entity invariants, concurrency semantics, writing
  briefs, adjudicating every review finding, running the real end-to-end checks, and
  committing. It does not fix review findings itself.
- **Implementer** — chosen per task, as `AGENTS.md` describes: agy Gemini 4 Hydrogen
  (high) for hard work, Codex `gpt-6-luna` at `max` for routine work.
- **Sonnet (Agent tool)** — the separate test author: writes tests from the spec, never
  from the implementation, and reports product bugs instead of fixing them.
- **Codex `gpt-6.1-sol` at `high`** — independent review.
- **Haiku (Agent tool)** — repo facts, mechanical edits, running tests and reporting.

## Launching from Claude Code

`codex-main` and `codex-alt` are PowerShell functions in the user's profile that only set
`CODEX_HOME`; the PowerShell tool runs `-NoProfile`, so set `$env:CODEX_HOME` directly as
in `AGENTS.md`. `codex-alt` carries the richer tool surface (Playwright, Chrome DevTools,
Blender, context7).

Run long implementer and review launches with `run_in_background` and wait for the
completion notification rather than polling.

## Tooling note

Bash heredocs in this environment corrupt backslash escapes. Use the `Write`/`Edit`
tools for any content containing `\\`, regex escapes or Windows paths.
