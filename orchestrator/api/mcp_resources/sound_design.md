# Sound design: plan, spot and mix sound for dread

Reference for agents who plan, spot, design or revise sound for a Shotwright scene.
Practitioner methods are experience-based and the cited studies use small samples. Judge
every cue in audiovisual playback.

## 0. Creator rule: almost never use procedural sound

Procedural synthesis (`generate_episode_sound`) sounds fake and unrealistic: in blind
review, generated breaths read as noise swells, rushes as oscillator sweeps, footsteps as
identical impulses, and gaps as digital silence.

- **Prefer real or neural audio sources:**
  - `generate_stable_audio` for ambience, room tone, textures, impacts, footsteps, and
    foley effects;
  - `search_freesound` and `acquire_freesound_sound` (when Freesound is enabled) for
    recorded sound effects and ambiences;
  - `create_asset` for recorded or sourced WAV layers;
  - `generate_indextts2_speech` for diegetic voice takes.
- **Use `generate_episode_sound` only as a last resort for a plain technical bed** (a
  faint noise floor or mains hum tucked under real sound) — **never** for footsteps,
  breath, wind, voices, impacts, or any sound the viewer is meant to notice.

## 1. Plan before spotting

- **Sound map.** Lay out time against concrete sound, musical sound, music and voice, with
  rows that line up under the sequence's intensity curve (`horror-direction`). Mark
  explicit sounds, environments, emotion words and transitions in the script. Group
  opposing themes into two-sided lists.
- **Location signatures.** Two or three recurring elements per place. Keep a constant
  element separate from event sounds. Build a territory bed that identifies the place,
  and it can be built from the threat's own material.
- **Hierarchy.** No more than two foreground elements at once, and one emotion per element.
  Do not let levels collapse into each other. Use variation and contrast, not volume.
- **Spot four moments separately:** the physical event, its first audible evidence, the
  character's recognition, and the visible confirmation. Decide whether they coincide or form
  a sequence.

## 2. Unseen sources and space

- A source that stays unseen holds suspense and makes the listener hunt for its cause.
  Showing it drains its power.
- **Active** offscreen sound raises questions and pulls the eye toward its source. **Passive**
  sound settles the space. Establish the passive bed first, then introduce one active anomaly.
- **Extension.** Vary how much of the world the sound suggests. Narrowing a wide sound world
  down to a single approaching sound builds dread.
- **Point of audition.** The image creates it. In found footage, the recording device's
  microphone is the point of audition, and sound perspective follows the camera's physical
  position and handling.
- Sound can reveal what the image does not. Picture and sound should carry different parts of
  the story.

## 3. Silence is a choice made per beat

- **Room-tone silence is the default.** Prepare it with a rich bed, then thin it to the
  place's own room tone or a single tick. Cutting to digital zero reads as a technical break.
- **Digital zero** is justified when the point of audition is a character's or device's hearing
  failing.
- **In found footage, "silence" can be the device's own noise floor.** Let it rise in
  stillness when the camera microphone's gain opens up.
- **Suspension.** Remove one expected sound, such as a building's hum or birdsong, without any
  character remarking on it.
- After a cut to near-silence, keep one anchoring sound.

## 4. Rhythm, pulse and the build

- A slightly irregular repeating element keeps the ear alert. A regular mechanical rhythm
  creates tension when it breaks. Change it gradually to hold the listener, or abruptly to
  startle.
- Slow, regular rhythm builds anxiety; a sudden shift startles.
- **The growing pulse.** One sound or pulse that grows across the sequence below conscious
  notice, changing meaning as the story intensifies.
- Tempo acts as an arousal dial, and a long pause genuinely calms, which makes it useful for
  false relief.

## 5. Scares

- A scare works when the moment before it feels safe.
- Keep Foley and breathing at normal level. Do not drop to silence before the hit, because
  that formula telegraphs the scare.
- **Try a near-instant onset.** Startle is elicited by loud sounds with fast rise times.
  Whether a ramped cinematic hit loses the reflex is unverified, so compare onset variants
  in playback. Shape the first ~500 ms of the impact in variants.
- **A false scare followed by the real one:** violating one expectation intensifies the next.
- **A withheld synch point** (the sound heard, the impact unseen) can disturb more than a
  delivered one.

## 6. Alarm, uncanny and restraint

- **Roughness (small-sample findings).** Screams cluster at ~30–150 Hz amplitude
  modulation, and adding modulation in that range raised perceived fear in a small lab test.
  Try it on entity sounds, alarms or score textures, and confirm it in playback.
- **Noise and distortion** are typical of horror soundtracks, though picture can cancel
  arousal effects seen in music heard alone. Judge them with the picture on.
- **Unrecognisable sources.** Soften or reverse a sound's attack. A processed familiar voice or
  phone ring turns strange.
- **Restraint.**
  - Thin out repeated entity vocals.
  - Keep processing secondary to the real performance (for example, keeping a possessed
    voice mostly natural performance with only subtle otherness).
  - Ground uncanny sound in organic sources.
  - Don't let the score bulldoze the point of audition.
- **Indifferent sound under horror.** Machine hum or a television carrying on "as if nothing had
  happened" intensifies the scene.
- Avoid stock horror sounds unless you are subverting them.

## 7. Recording devices and analog media

- **Camera-microphone profile.** Write one for the specific recorder and capture mode. The
  options are:
  - mono or limited stereo;
  - limited low end;
  - automatic or manual gain;
  - handling noise and wind noise.

  Gain behaviour is device-dependent. In found-footage passages, choosing mono, limited bass,
  no score, and an over-sensitive mic lets the noise floor rise in stillness and duck or clip
  on loud events, while tape glitches give short windows where the mix can exceed the device.
  That is one style choice, not a requirement.
- **Tape and broadcast:** linear tape has reduced highs at slow speed. Wow and flutter are pitch
  fluctuation. Test tones and recorded alert signals have regulatory limits. A medium's
  artifacts can run as continuous texture, with hidden content at the edge of intelligibility.
- **On-the-air sound** (radio, phone, tape) ignores room physics and carries a device
  signature.

## 8. Low end and playback

- Bass weight depends on the playback chain. Small speakers reproduce little physical low
  end, and perceived bass there comes from audible upper harmonics, though there is no
  universal cutoff. To make a rumble more present, add mid and high content rather than more
  lows. Pair any low-frequency event with an audible companion cue.
- Content below ~20 Hz is unlikely to reach most viewers, and hearing thresholds there require
  high levels. Check the low end on the intended playback devices.
- Make weight physically by worldizing it, sending the sound through materials or a
  transducer.
- **Never deliver extreme low-frequency or startle levels.** Disclose any low-frequency or
  startle stimulus when testing with an audience.

## 9. Not established — do not use as rules

The following claims are **not supported** by reliable evidence:
- infrasound at ~12 Hz causing nausea;
- infrasound causing fear;
- ultrasonic unease, except loud tones that some listeners can actually hear;
- "65 Hz resonates in the pelvis";
- the "77 Hz siren";
- brainwave entrainment from drumming or binaural beats;
- fixed emotions for musical intervals;
- voice "personalities" read from formants;
- "15 seconds breaks the tonal link".

## 10. Workflow and review

- Keep authored sound separately editable: `assemble_cut` binds `audio_tracks` WAVs by
  SHA-256, so an audio-only revision reuses existing video renders without re-rendering.
- Review at normal playback, on the intended devices and in mono. Check that:
  - the required cue is audible through the bed;
  - silence reads as intended rather than as a dropout;
  - the hit lands on its planned frame.
- Keep observations, source guesses, measurements and creator decisions distinct. Model
  listening is advisory only. Trust agy for sound timing and realism, but verify sound
  identity and all picture claims; Qwen remains an available fallback.
