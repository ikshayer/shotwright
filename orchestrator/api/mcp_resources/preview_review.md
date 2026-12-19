# Preview review: judge what the viewer actually gets

Reference for agents who review a Shotwright preview, take or edit. Read it before reporting
on a render or cut. Review informs the creator. Approval binds only the exact version or edit
the creator names.

## 1. Watch the way an audience will

- Use **`render_preview`** to check composition and framing; it may be a quick flat-grey
  inspection render. Use **`render_still`** to judge photographic appearance, lighting,
  and materials. A still cannot establish motion, pacing, or how the shot plays over time.

- Judge pacing and timing **at normal speed, forward**. Use frame stepping only afterwards,
  to locate a problem you already noticed. Scrubbing hides rhythm.
- Watch at delivery size and aspect. Low-resolution previews bias the editor toward cutting
  early, so confirm holds at delivery resolution before locking timing.
- See only what is on screen, as the audience will, not what you know was built. Review cold
  where possible: after a break, or with someone who has not heard the premise.
- Review sound and picture together, since picture context can alter or cancel how noisy
  sound reads on its own.
- First describe what happened in playback. Only then compare it with the brief.

## 2. Review the sequence before the shot

- First, does the sequence build? Score it beat by beat against the tension plan:
  - Is the visual peak at the climax?
  - Do the spikes follow the chosen template (for example, rising toward the climax)?
  - Is the exposition calmer than the climax?
  - Does release follow peaks?
- Only then judge individual shots. A shot-level variant judged outside its sequence tells
  you little about dread.
- Order of priority for a cut: emotion, then story, then rhythm, eye-trace, the 2D screen
  plane, and 3D space. Getting the higher criteria right hides problems lower down. Spatial
  correctness alone proves nothing.

## 3. What can be measured and what needs a viewer

The agent can measure:
- a clue's first visible frame, found by diffing against a no-clue control render;
- its contrast and size;
- whether it forms during camera motion;
- its 3×3 grid quadrant against the frame's attention attractors (movement, brightness,
  saturation, faces, contrast);
- cue onsets against picture events;
- levels and clipping;
- probed duration and aspect;
- frame-by-frame continuity against a control render.

These show whether something *could* register.

A viewer is needed for:
- whether it *did* register;
- whether the scene builds;
- whether it is frightening;
- whether the recording reads as real.

Do not claim these from measurement or from stills.

## 4. Testing a clue or a scare

- **Ask a cold viewer** at normal speed:
  - what they noticed, and when;
  - what they expected;
  - what they felt.

  Ask about feeling as well as seeing.
- **Variant order.** When comparing variants, order them, or use separate viewers, so that
  seeing one cannot teach the viewer where to look in the next.
- **Expectation.** Disclose low-frequency or startle stimuli. Remember that expectation
  itself changes reports.
- **Sample sizes.** Small viewer counts show whether something can work, not how audiences in
  general respond.

## 5. Report format

For each finding, give:
- an anchor: the frame or event on an identified take or cut;
- the observable problem;
- its consequence for the brief;
- the smallest change that would fix it, and how to re-check it.

Separate the categories:
- measurable faults: collision, sync drift, clipping, crop, dropout;
- craft judgments: weak anticipation, an unmotivated move;
- model advice: trust agy for sound timing and realism, but verify sound identity and all
  picture claims, especially text and numbers; agy and Qwen reports may hallucinate or echo
  the prompt;
- creator decisions.

State what stayed unverified, for example that motion was judged from stills.

## 6. Common review faults

- Calling a successful render, a hash match or a score an approval.
- Judging timing from contact sheets, which miss brief events.
- Reporting that a clue "is visible" when only the measurement says it could be.
- Treating practitioner advice or general filmmaking principles as audience data for this
  footage.
