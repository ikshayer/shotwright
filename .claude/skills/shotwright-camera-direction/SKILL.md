---
name: shotwright-camera-direction
description: Plan framing, lens, camera movement and in-world camera behaviour for Shotwright shots; place or hide clues; emulate camcorder and CCTV devices; diagnose unreadable reveals.
---

Start with the attention change: what must enter, leave or stay at the edge of the frame, and
who notices it. Read the packaged reference
[cinematography](../../../orchestrator/api/mcp_resources/cinematography.md)
(`cctv-pipeline://references/cinematography`) first. Read `horror-direction` first for the
sequence plan, and `scene-realism` first for set building. The technique cards are
[T-02 to T-05, T-07, T-14, T-16 and T-17](../../../spikes/32_filmmaking_knowledge/TECHNIQUES.md).

- **Movement.** Motivate every move as a search, a reframe or a reveal. In first-person
  footage, the walk, stop, listen and turn need the operator's decision, not continuous
  shake.
- **Escalation.** Let camera behaviour escalate with the story's intensity curve: static
  early, more fluid or more chaotic later, and roll and diagonals toward the peaks. Give each
  change an in-world cause.
- **Clues.** Decide whether a clue should be noticed or missed, then place it against the
  frame's attention attractors (movement, brightness, saturation, faces, contrast), the 3×3
  attention grid, and any camera motion.
- **Recording device.** For in-world cameras, write a profile before rendering: lens and depth
  of field, low-light behaviour, autofocus, white balance, overlays and record-start
  artifacts. Write camera rules covering possible positions and moves.
- **Before expensive work.** Inspect the real camera at setup, cue, reveal and reaction.
  Check clearance and occlusion over time, using the
  [geometry checks](../../../spikes/32_filmmaking_knowledge/EXECUTION.md#x-04). Watch a short
  uninterrupted preview at normal speed, with scratch audio, inside its sequence.

Common faults: unmotivated drift, turning before the cue, accidental concealment, a clue in an
unwatched quadrant, mismatched screen direction, and a uniform "VHS filter" standing in for
device behaviour. Accept the shot when ordinary playback shows the intended attention change
without explanation.

Example: "Hold on the closed doors through the click. Stop walking, then turn toward the
sound after a brief hesitation."
