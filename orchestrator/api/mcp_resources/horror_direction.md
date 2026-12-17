# Horror direction: plan what the viewer knows and how dread builds

Reference for agents planning a horror scene, sequence or episode in this pipeline: found
footage, CCTV, analog horror or conventional coverage. The creator directs and approves. This
guidance grants no approvals and no inference budget. Every claim here is practitioner
testimony, textbook guidance or small-sample research, not measured audience response to
your footage.

## 1. Work in this order

1. **Tension plan.** Write the beat list with intensity and viewer knowledge (section 2)
   before building anything.
2. **Sequence preview.** Build the whole sequence at its intended length as a cheap preview
   with scratch audio (following `sound-design`: use Stable Audio, Freesound, or recorded
   layers, not procedural synthesis), and review it at normal speed. Ask first whether it
   builds at all.
3. **Shot variants.** Only after the sequence builds, test single variables: clue timing,
   framing or cue onset. Test them **inside** enough of the sequence to establish its normal
   and its build. A short fragment that begins at the disturbance is too short to judge dread.
4. **Review**, using the `preview-review` reference.

## 2. Plan escalation as an intensity curve

- Label every beat as **exposition, conflict, climax or resolution**. Give each one a story
  intensity from 0 to 100, defined as the degree of conflict, and graph it against time.
- One planning template is a **jagged rise rather than a smooth ramp**: intensity falls back
  toward the baseline after each spike, later spikes rise higher, the climax is the highest
  point, and the resolution drops so the audience can recover. It is a template, not a law.
- Give each unit an open question and a complication, and delay the answer: "make them
  wait." Alternate intensity with release.
- Keep the exposition calmer than the climax. A busy, alarming opening leaves nowhere to
  escalate.
- Choose the one to three components that will carry the build (camera, lens, light,
  space, rhythm, sound) and hold the rest constant on purpose. If every component stays
  constant by default, there is no visual build at all.
- Tie the spikes to threat or clue events. If you use the rising template, make each spike
  more extreme than the last. Ambiguous space and the subject hidden in darkness suit the peak.
- A build with no payoff (a slow push-in that finds nothing) is valid. It makes later
  scares land harder.

A plan row records: beat · story intensity · what the viewer knows or suspects · what the
character knows · the component state for each carrying track · the sound-map entry · the
clue or threat event.

## 3. Choose who knows what

- **Viewer ahead of the character.** Show the danger early, then make the viewer wait.
  Use wide frames that isolate the character while showing more of the space, an
  audience-only sound, and a planted clue.
- **Discover alongside the character.** Ordinary framing, with the camera style changing
  at the character's moment of recognition.
- **Withhold.** A planned rule keeps a face, source or object unseen, through framing,
  focus or tone. An unseen sound source keeps its power until it is shown.
- Record per clue who learns it first. For a misjudging character, keep two readings
  available until the reveal.

## 4. Establish the normal, then make it wrong

- Play the ordinary layer sincerely. The opening should not announce horror, and naturalistic
  light and undatable design make the later intrusion land.
- Give each location a stable light signature and a territory sound bed. Follow the
  `sound-design` source rule: build beds, Foley, impacts, breath, and noticeable cues with
  `generate_stable_audio`, Freesound (`search_freesound` / `acquire_freesound_sound`), or
  recorded audio (`create_asset`) — never procedural synthesis (`generate_episode_sound`),
  which sounds fake and should be limited to a faint technical bed under real sound.
- Then depart once, with a plausible source. Options:
  - a sourced light deviation;
  - an expected sound suppressed with no character comment;
  - a repeated route with one element changed each pass;
  - a turning-point detail, after which the unchanged place is covered differently;
  - an early cue whose later return alone carries the threat.

## 5. Dread, suspense and startle are different tools

- **Dread** accumulates as interpretation grows less certain. Holds, gaps and withheld
  sources carry it.
- **Suspense** comes from knowing what might happen and waiting for it.
- **Startle** is elicited by loud, fast-rising sounds, and in practice it lands after a moment
  that feels safe. Keep Foley and breathing at normal level rather than dropping to silence
  before the hit. A predictable silence followed by a hit telegraphs the scare.
- **False relief** inside one continuous shot: establish safety, then break it without a
  cut.
- **Less is scarier.** Thin out repeated entity sounds, ground uncanny material in real
  organic or generated Stable Audio / Freesound sources (per `sound-design`, never
  procedural synthesis for voices, breath, footsteps, or impacts), and don't explain the
  threat before it can register.

## 6. First-person and in-world cameras

- State who holds each camera, why it is still recording, and what it can physically see.
  Track the camera's owner, support and recording state at each change. A practical need,
  such as an on-camera light being the only light, can motivate recording.
- Write camera rules: positions, permitted moves, and the point of view the camera must never
  fake. A second camera needs its own in-world owner.
- Plan falls and set-downs as authored moves with a chosen landing view.
- Escalate the camera's behaviour with the story, giving each change an in-world cause.
  Follow the `cinematography` reference for the device profile.

## 7. Common faults

- Testing a dread variable outside a sequence that has built tension.
- Peaking early, holding intensity constant, or leaving every component uncontrolled.
- A clue the viewer could not plausibly notice, or one so stressed it becomes the subject.
- Explaining the threat, or showing its source, too early.
- Stock horror signals (howling wind, chain clanks, a tritone) used straight, which invite
  a laugh.
- Generic grain or shake standing in for a planned recording device.
- Using procedural synthesis (`generate_episode_sound`) for footsteps, breath, wind, voices,
  impacts, or primary ambience instead of Stable Audio, Freesound, or recorded audio.

## 8. Not established — do not use as rules

- No audience data shows the best shape of a tension build. Test with a cold viewer.
- The available evidence does not establish that infrasound reliably induces fear. Expectation
  and suggestion can shape what people report. Priming an audience is an available, honest
  lever.
- Interval-emotion tables (for example "the tritone is demonic") are not universal. Preference
  for consonance is culturally variable, while an aversion to acoustic roughness is shared more
  broadly and added roughness raised perceived fear in small lab samples.
