# Scene lessons

Things worth knowing before you build or improve a scene with Shotwright. They are
observations, not rules. Most come from one night interior, *The Last Return* (a bathhouse
key office, 2026-12-21 to 2026-12-24), so ignore anything that doesn't fit your scene, and
correct this file when you learn something better.

How the tools work is in the MCP reference
[scene-realism](../orchestrator/api/mcp_resources/scene_realism.md). This file covers what
paid off, what wasted time, and what is still unsolved.

## The short version

1. Improve one scene over several rounds. Starting again throws away what already works.
2. Get the lights and the layout right with the props you have, then generate new props.
3. Generate the shape of a prop, and script the parts that must touch, hang or line up.
4. Look at every still at full size and write down the few things that look fake. That list
   is the next round.
5. Lighting became convincing early. Surfaces did not: cloth, tiles, clean metal.
6. Decide the camera early. Several fixes had to be redone for a second angle.

## What made the biggest difference

**Light, first.** The largest early gain cost no generated props. An invisible light over the
desk and a flat glowing disc on the wall were replaced by a lamp and a wall fitting that
visibly light the room. A dim, cool light from a street window behind the camera then opened
up the black areas. Put the brightness in the lights, so that exposure can stay near 0.

**Something to see through the doorway.** A lit, wet passage beyond the door gave the room
depth and made it feel like part of a building.

**Signs that someone works there.** Keys on the hooks, an open ledger, a coat, a mug and a
lamp cord. Empty shelves and bare desks looked fake however good the materials were.

**Wear with a cause.** Damp under a leaking pipe, dirt where hands reach, paint chips at foot
and hand height. Even dirt over everything looked worse, and so did a decorative crack.

**Real scans for large surfaces.** A scanned wood top and layered terrazzo (chips in several
sizes, pits, uneven polish) held up better than simple procedural patterns.

**Small irregularities.** Each key with its own turn and lean, doors hung slightly unevenly,
an uneven coat. Repetition is easy to spot in a wide.

## Choosing how to make something

| Need | What worked | What didn't |
|---|---|---|
| Solid object with character (lamp, bell, cabinet, ledger, coat) | Z-Image reference, then TRELLIS | |
| Thin or draped cloth lying on something | Cloth simulation in the Location script | Four TRELLIS towels: two were cancelled after 20 minutes or more, one had a torn underside, and one looked like a folded newspaper |
| Readable text or numbers | The reference image, or a printed texture, placed on the prop by the script | Text on the TRELLIS mesh: a "13" came back garbled |
| Small fittings (drawer pulls, screws, hooks, plates) | Modelled in the script | Fittings on generated furniture came out melted |
| Generic background furniture | A CC0 download, checked in preview | Generating it is slow: the desk took 21 minutes, though it was good enough to keep |
| An object that must rest on another | Script it, and measure the contact by casting rays on the real mesh | Placing it by eye |

- **References.** Leave measurements out of the prompt: they produced arrows and dimension
  labels. Ask for one connected object. Reject a wrong reference before meshing, because a
  reference takes about 3 minutes and a mesh about 12.
- **Proportions.** Read the mesh's own size before choosing its box. Boxes guessed from
  imagination had stretched several props between 1.4 and 3.6 times.
- **Leftovers.** Meshes can carry scraps of the reference, such as part of the hook a coat
  hung on. Look at every view of the turntable.

## Contact and small details

- "Looks attached" is not the same as attached. Number plates that looked fine in the wide
  stood 10 to 44 mm in front of the wood, and only their shadows in the close-up showed it.
  A ray check finds this in seconds.
- Solve a pose for every camera that sees it. A key lying flat was right in the insert and
  vanished in the wide. The final pose was scored for contact, for both cameras, and for how
  much the tray rim hides.
- Check that an important object is big enough in the frame. In the closing wide the "13" is
  only about 20 px across, which is easy to miss.
- A lamp's own base and guard can cast an ugly ring on the wall. Turning off shadows for
  those parts fixed it.
- "Penetrates by 46 cm" warnings on small parts such as screws and handles were wrong: those
  parts were barely touching. Check with a measurement before moving anything. (A fix was in
  progress on 2026-12-24.)

## Time

Measured on this machine for this project, completed jobs only, waiting in the queue excluded:

| Job | Typical | Range | Jobs |
|---|---|---|---|
| Room build (`build_location`) | 86 s | 53–292 s | 57 |
| Scene build | 54 s | 8–172 s | 52 |
| Still, mostly 1920x1080 in Cycles | 202 s | 26–313 s | 44 |
| Z-Image reference | 161 s | 77–282 s | 28 |
| TRELLIS mesh | 711 s | 360–1,642 s | 18 |
| MatFuse maps | 36 s | 34–38 s | 5 |
| Turntable | 7 s | 7–18 s | 18 |

- Meshes took the most time by far: about four hours for 18 of them. Queue them while there is
  other work to do, and never in front of a still you are waiting for.
- `standard` detail was not reliably faster than `hero`. Runs varied more than settings did.
- Mesh progress appears to follow elapsed time, so "83%" does not mean it is nearly done.
- A 64-sample still took 47 s and was enough to check a placement. Save full quality for
  judging the look.
- All 15 failed meshes were lost because the server stopped with the AI session, not because
  of the prop. Start it with `shotwright start` before queueing long jobs, and check
  `jobs_outlive_ai_session` in `health`.

## Saving tokens

- Give the scene agent one notes file, newest round first: current versions, best stills, what
  changed and why, what still looks fake. A resumed agent can then carry on without rereading
  the project.
- Keep rounds to 45 to 60 minutes with a clear goal and a list of required stills.
- Use one script for all states of a room, with a single `STATE` value. Separate copies drift
  apart, and each fix has to be sent several times.
- Send `script_patch` instead of the whole script.
- Avoid `detail: true` on scene jobs unless you need per-frame data, and avoid listing every
  job. Both filled the context with little of use.
- Changing only placements, materials or environment doesn't need `build_location`. Changing
  the script or its assets does.
- When a still shows an old fault, cancel your own queued builds that would render it again.

## Judging stills

- Judge at full size. Contact sheets hide soft edges, floating parts and stiff cloth.
- Some image viewers and previews reduce the colours, which looks like banding or scuffs.
  Check the PNG itself before fixing it.
- The agent that built a scene scores it too kindly. Ask for "what still gives it away"
  instead of a mark out of ten, and let the creator decide.
- Avoid a room-corner view unless the creator asks for one. The first draft of this script
  asked for a wide "from the entrance corner", and that should have been questioned then.

## Still unsolved

Ideas to try, none of them tested:

- **Heavy cloth.** The coat looks smooth and leathery. Try MatFuse or a scanned fabric for the
  weave, or a cloth simulation for the folds.
- **Tiles.** Too clean and even. Try different tones, slight tilts, stained grout and a few
  chips.
- **Handling wear** on brass, tags and enamel signs, which look new next to an old room.
- **Soft edges** on generated furniture in close-up. Try script-built trim over them.
- **MatFuse on large surfaces.** In the first pass it added fine surface detail to props
  (enamel, cotton, oak). The oak was later taken off the desk and cabinet, and no new maps were
  made in the second pass, so walls, tiles and the coat are untested. The first enamel came back
  as wood and the first towelling as bark; shorter prompts worked better. Check the normal and
  roughness maps, not only the colour.
- **Exteriors.** Everything here is an interior.
