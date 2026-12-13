# CameraProfile Fields, Ranges, Defaults, and Merge Rules

Reference for `pipeline_create_camera_profile` (`based_on` + `overrides`) and
`pipeline_revise_camera_profile` (`changes` + `expected_version`).

## Seeded Project Profiles

Every project is seeded with three base profiles:

- `dvr-2005`: measured color CCTV DVR (`640x480`, `4:3`, `12 fps`, `libx264`).
- `low-light-bw`: night monochrome CCTV (`352x288`, `4:3`, `10 fps`, `monochrome_night=true`, `"CAM 03"` overlay).
- `consumer-2002`: handheld consumer camcorder (`640x480`, `4:3`, `30 fps`, `camera_mode="non_cctv"`, `camera_mount="handheld"`, no overlay).

## Patch Merge & Server-Managed Fields

- Non-empty nested JSON objects merge recursively onto the base profile (`based_on` head for creation, or the current head for revision after CAS on `expected_version`).
- An empty JSON object (`{}`) replaces the field with `{}`, so it takes that model's defaults: for the four top-level effect fields (`noise_model`, `grade_white_balance`, `overlay_model`, `analog_artifacts`) that means neutral/off, whereas an `analog_artifacts` group (`head_switching`, `tracking_noise`, `vhs`, `signal`, `noise`, `ringing`) set to `{}` is switched on with its non-neutral defaults (for example, `{"analog_artifacts": {"vhs": {}}}` enables LP tape processing with edge wave 0.5, and `{"analog_artifacts": {"head_switching": {}}}` enables head switching at height 8, shift 72).
- Arrays, scalars, and `null` replace the base value (`null` switches an `analog_artifacts` group or nullable field off).
- Server-managed keys refused in `overrides` and `changes`: `camera_id`, `version`, `supersedes`, `schema_version`.
- `profile_name` is supplied as its own top-level field on creation (refused in `overrides`) and is allowed in `changes` for renaming (note: `profile_name` carries no post-only tag, so changing it triggers rebuild invalidation).

## Post-Only vs Rebuild-Triggering Split

### Opt-in Camera Effect Fields (Post-Only)

Each of these nine camera effect fields is opt-in: neutral values keep the stored `PostProfile` behavior. Active camera fields override a `PostProfile` stage of the same family: `noise`, `fps` cadence, `colortemperature`, `colorchannelmixer`, `eq`, `gblur`, `unsharp`, and clock overlay. Post-only edits re-derive from the existing master without re-rendering and mark affected `review`/`approved` Shots `post_stale` when the derived `PostProfileSpec` hash changes.

- `bitrate_kbps` (`int | null`, `16-20000`, neutral `null`): selects target-rate encoding with `-b:v` and `-maxrate` at the target, `-bufsize` twice the target, and no CRF; it is a rate target rather than a minimum, and `block_artifacts` can hold actual bitrate well below it when its quantizer floor limits a dark or static scene.
- `decimation_pattern` (`str | null`, neutral `null`): accepts 1-16 positive colon-separated source-frame spans for an uneven cadence whose mean must equal `source fps / fps`.
- `noise_model` (`{luma: 0-100, chroma: 0-100, temporal: bool = true, uniform: bool = true}`, neutral `{}`): adds seeded component noise.
- `chroma_smearing` (`float`, `0-16` storage pixels, neutral `0`): blurs chroma horizontally only.
- `block_artifacts` (`float`, `0-1`, neutral `0`): raises the `libx264` quantizer floor and weakens deblocking (other codecs are refused).
- `sharpening` (`float`, `0-3`, neutral `0`): sharpens luma with 5x5 `unsharp`.
- `grade_white_balance` (neutral `{}`): accepts `temperature_k` `1000-40000` K (`6500` neutral), `red_gain`/`green_gain`/`blue_gain` `0.25-4` (`1` neutral), `brightness` `-1..1` (`0` neutral), `contrast` `0..3` (`1` neutral), and `saturation` `0..3` (`1` neutral), using `colortemperature`, `colorchannelmixer`, and `eq`.
- `overlay_model` (neutral `{}`): accepts `camera_id_text` (nonempty printable string without control characters, newlines, or leading/trailing whitespace), `clock_epoch` (`int >= 0`), `clock_format` (using only `%Y %y %m %d %H %M %S %p %I %b %a %j` plus digits, letters, spaces, and `/ - : . , [ ] ( )`), `fontsize` (`int` `6-96`), `x`/`y` (`int >= 0`), and `placement` (`in_recording | on_playback`).
- `analog_artifacts` (neutral `{}`): optionally activates the pinned, single-threaded `ntsc-rs` (`ntscrs` core crate) v0.9.7 NTSC composite tape stage. Its typed groups default to `null` (off); `{}` enables a group with its non-neutral defaults, and `null` switches a group off:
  - `head_switching`: `height`/`offset` `0-24`, `horizontal_shift` `-100..100`, optional mid-line `position`/`jitter` `0-100%`.
  - `tracking_noise`: `height` `0-120`, `wave_intensity` `-50..50`, `snow_intensity` `0-1`, `snow_anisotropy`/`noise_intensity` `0-100%`.
  - `vhs`: `tape_speed` (`SP|LP|EP|none`), `chroma_loss` `0-100%`, `edge_wave` (`intensity` `0-20` px, `speed` `0-10`, `frequency` `0-0.5`, `detail` `1-5`), optional `sharpen` (`intensity` `0-5`, `frequency` `0.5-4`).
  - `signal`: `composite_sharpening` `-1..2`, `luma_smear` `0-1`, `phase_error`/`phase_noise` `0-100%`, `horizontal_delay` `-40..40`, `vertical_delay` `-20..20`, `chroma_lowpass_in`/`chroma_lowpass_out` (`None|Light|Full`), `chroma_demodulation` (`Box|Notch|OneLineComb|TwoLineComb|TwoD|TwoDAdaptive`), `input_luma_filter` (`None|Box|Notch`), `field_mode` (`Alternating|Upper|Lower|Both|InterleavedUpper|InterleavedLower`), `filter_type` (`ConstantK|Butterworth`), `vertical_chroma_blend` (`bool`).
  - `noise`: `composite`/`luma`/`chroma` (`intensity` `0-100%`, `frequency` `0-1` or `0-0.5` for chroma, `detail` `1-5`), `snow_intensity` `0-100`, `snow_anisotropy` `0-100%`.
  - `ringing`: `frequency` `0-100%`, `power` `1-10`, `intensity` `0-10`.

These groups stack additively with existing camera effects. `in_recording` clocks/REC are tape-processed; `on_playback` clocks stay crisp at cut assembly. `edge_wave` adds horizontal picture waviness, not audio wow/flutter. PAL colour behavior is not implemented.

Active tape effects require an explicit `sha256:<64 lowercase hex>` executable pin in `CameraProfile.analog_artifacts.ntsc_pipe_sha256` or `PostProfile.pinned_binaries['ntsc-pipe']`. Get the digest from `tools/build_ntsc_pipe.ps1`. If both pins are set, they must match.

### Core Post-Only Fields

Neutral values are the listed defaults:

- `codec` (`str`, default `'libx264'`): selects the output encoder.
- `storage_resolution` (`tuple[int, int]`, both positive, default `[640, 480]`): sets output pixels.
- `display_aspect_ratio` (`str`, default `'4:3'`): determines sample aspect ratio.
- `fps` (`float > 0`, default `12.0`): output frame rate.
- `frame_drop_schedule` (`list[ArtifactScheduleEntry]`, default `[]`): post-decode drop/freeze windows.

### Rebuild-Triggering Fields

Rebuild-triggering fields affect the Blender render and mark affected `approved` (and `post_stale`) Shots `stale`:

- `camera_mode`: `'cctv' | 'non_cctv'` (default `'cctv'`).
- `field_of_view_mm`: `float > 0` (default `12.0`).
- `barrel_distortion`: `float` (default `0.0`).
- `exposure_ev`: `float` (default `0.0`).
- `practical_light_color_k`: `int > 0` (default `3200`).
- `practical_light_intensity`: `float >= 0` (default `1.0`).
- `monochrome_night`: `bool` (default `false`).
- `camera_position`: `tuple[float, float, float] | null` (default `null`).
- `camera_mount`: `str | null` (default `null`).
- `depth_of_field`: `float | null` (default `null`).

They control render-time camera class/framing, lens distortion, exposure, practical-light color/intensity, monochrome capture, camera placement/mount, and depth-of-field blur.
