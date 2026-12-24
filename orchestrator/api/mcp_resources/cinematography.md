# Cinematography: framing, movement, light and the recording device

Reference for agents who frame, move, light or emulate a camera for a Shotwright shot. Read
`scene-realism` before building or dressing a set, and `horror-direction` before planning the
sequence. These are textbook principles and practitioner accounts. Verify every choice in a
rendered preview at delivery size.

## 1. Framing and attention

- **What draws the eye:** movement first, then brightness. After those come the most
  saturated colour, eyes and faces, and the element with the most contrast. Viewers drift
  toward the centre of the frame and spend little time on peripheral detail.
- **One centre of interest per frame.** Check that nothing sharper, brighter or more mobile
  competes with it.
- **Frame edges and empty space carry weight.** The four edges of the frame have a visual
  force all their own. Empty space in the direction of a gaze or a sound gives the viewer
  somewhere to expect a threat. Once the edge is established as the place threats come from,
  viewers watch it.
- **Priming:** plant a clue visibly but keep it secondary to the subject. Stress it too much
  and it becomes the subject.
- **Clue placement.** To make a clue get noticed, give it motion or brightness while the rest
  is quiet, or put it near the centre of attention. To keep it missed, put it in another
  square of a 3×3 grid with nothing leading the eye there, or let it form during motion.
  Suspense narrows peripheral processing, so put clues before the peak.
- **Surface divisions** such as door frames, lift walls and openings fence the viewer's
  attention and can trap the character.

## 2. Lens, perspective and depth

- Wide lenses expand depth and exaggerate approach. Long lenses compress space and mute
  movement toward the camera. Hold an approaching threat small in a wide frame rather than
  cutting in or using a long lens.
- Deep space is more intense than flat space, so plan which beat earns the first deep view.
  Depth cues include texture, size change and convergence. A textureless corridor reads flat.
- **Ambiguous space** means the viewer cannot judge size or spatial relationships. Make it
  with stillness, objects of unknown size, camouflaging pattern, mirrors and disorienting
  angles. It collapses as soon as an object of known size appears, so use it at peaks only.
- Found-footage cameras commonly use wide lenses and deep focus (for example f/5.6–8, a 24 mm
  prime, or 11–35 mm focal lengths), departing by design from conventional normal-lens POV
  framing. These are production choices, not a rigid rule.

## 3. Movement

- Every move needs a motivation. It should search, reframe or reveal, and end on new
  information. Unmotivated moves remind viewers they are watching a fiction.
- Handheld footage reads as human observation, and the tripod as omniscience. A deliberate
  shift between the two marks a dramatic change.
- A 3D move (a dolly, or handheld in depth) is more intense than a pan or zoom. At a
  180° shutter and 24/25 fps, give an object about 3–5 s to cross the frame to avoid
  strobing. At other settings, verify in playback.
- **Roll:** small continuous roll is operator texture. A large tilt should begin on a story
  beat. Verticals reveal roll most, and diagonals are more intense.
- **Escalation grammar:**
  - Stay static early so that later movement lands.
  - A camera progression can move from steady to gimbal to handheld to body rig, switching
    at the character's moment of recognition.
  - Widen the lens in the finale.
  - In found footage, each change needs an in-world cause.

## 4. Tone and light

- **Name the subject first.** A lit doorway with a silhouetted figure reveals "a person in
  the doorway". The same figure in a dim, graded doorway is hidden. A face against a bright
  window is hidden if the face is the subject. Hiding the subject must be done with tone, not
  only with an obstruction.
- **Location light signatures.** Give each place a stable, motivated light state. An anomaly
  is a brief deviation from it, and that deviation needs an in-scene source.
- **Two kinds of darkness:**
  - motivated darkness with readable pools of light;
  - visible-but-wrong low ambient light with no pure black, for uncanny familiar places.
- Keep shadows recoverable in the render; a post lift does not restore tones. Check the
  darkest beats in the delivery encode and on more than one display.
- If a practical lamp cannot expose both itself and the actor well, because dimming it enough
  to see the lamp loses the actor, add a supplementary source from the lamp's direction.
  Otherwise let the fixture light the scene, as `scene-realism` describes.
- Light and colour can escalate: darker and less saturated as the story deteriorates.

## 5. Emulate the recording device

Write a profile for each in-world camera before rendering, and check every shot for drift
toward a CG or clean-video look. Emulate behaviour, not only a texture.

| Device behaviour | What to emulate |
|---|---|
| Low light | Slow shutter (1/30–1/4 s) and smear, gain speckle, autofocus that fails or locks |
| Autofocus | Hunting on low-contrast walls, sky, glass |
| White balance and backlight | A cast that settles slowly between spaces, a backlit subject going dark |
| Date stamp | Burned in; auto date shows ~10 s at record start; an unset clock shows dashes |
| Stabiliser, zoom, transitions | Residual shake, digital-zoom softening, rough record-start joins, long-play mosaic noise |
| Tube cameras (1980s) | Highlights burning in, crushed blacks after VHS transfer, scan lines when underexposed or moving |
| CCTV | Time-lapse field rates (under 5 fields/s), recorded overlays, DC-iris breathing, IR-cut switch to greyscale with focus shift |
| Camera microphone | See the `sound-design` reference. Write a profile per recorder and mode, covering channels, low end, gain and handling or wind noise. |

Device behaviours can carry story, such as a stopped timestamp, a time-lapse gap or a
day/night switch. Keep them consistent with the device's mechanics, or break them on purpose.

## 6. Checks before refinement

- Inspect the actual camera at setup, cue, reveal and reaction. Check clearance and
  occlusion over time, not only a bounding box on the first frame.
- Watch a short uninterrupted preview at normal speed, with scratch audio, for any timed
  camera or body action.
- For a clue, diff against a no-clue control render to find its first visible frame. Report
  its contrast, its size, and whether it forms during camera motion.
