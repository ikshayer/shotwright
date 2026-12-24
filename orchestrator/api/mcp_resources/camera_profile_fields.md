# CameraProfile Fields, Ranges, Defaults, and Merge Rules

Reference for `pipeline_create_camera_profile` (optional `based_on` + `overrides`) and
`pipeline_revise_camera_profile` (`changes` + `expected_version`), plus `PostProfile`
overlay configuration.

Read `pipeline_get_camera_profile` without `camera_id` to list project profiles, or with
`camera_id` to read one full current profile, including camera position, target, focal
length, depth of field, focus distance, and exposure. Use its `expected_version` value for
`pipeline_revise_camera_profile`; create and revise results return the same token. On a
`version_conflict`, the top-level `expected_version` is the current token to pass next.

## Seeded Project Profiles

Omit `based_on` to start at `1920x1080`, `16:9`, `24 fps` with neutral camera effects. Supply `overrides.camera_mode` (`cctv` or `non_cctv`) when creating a profile this way.

To inherit an existing profile's current values, set `based_on` to its camera ID. Fields omitted from `overrides` keep the base's values. Every project includes three analog bases:

- `consumer-2002`: handheld consumer camcorder (`640x480`, `4:3`, `30 fps`, `camera_mode="non_cctv"`, `camera_mount="handheld"`, no overlay).
- `dvr-2005`: colour DVR security camera (`640x480`, `4:3`, `12 fps`, `camera_mode="cctv"`, `libx264`).
- `low-light-bw`: night monochrome security camera (`352x288`, `4:3`, `10 fps`, `camera_mode="cctv"`, `monochrome_night=true`, `"CAM 03"` overlay).

## Patch Merge & Server-Managed Fields

- Non-empty objects merge recursively into model-typed fields (and matching-discriminator union fields); `{}`, mappings, lists, scalars, `null`, and union objects switching discriminator replace whole (`{}` takes model defaults — off for the four top-level effect fields `noise_model`, `grade_white_balance`, `overlay_model`, `analog_artifacts`, and on with non-neutral defaults for an `analog_artifacts` group such as `head_switching`, `tracking_noise`, `vhs`, `signal`, `noise`, or `ringing` — while `null` switches an `analog_artifacts` group or nullable field off). Creation applies these rules to the chosen base or model defaults. Revision applies them to the current head after checking `expected_version`.
- Server-managed keys refused in `overrides` and `changes`: `camera_id`, `version`, `supersedes`, `schema_version`, `render_semantics_version`.
- `profile_name` (`str`, min length 1, non-blank) is supplied as its own top-level field on creation (refused in `overrides`) and is allowed in `changes` for renaming (pure label: changing it invalidates no shots and revokes no cut approvals).

## Post-Only vs Rebuild-Triggering Split

### Opt-in Camera Effect Fields

These camera effect fields are opt-in: neutral values keep the stored `PostProfile` behavior. Active camera fields override a `PostProfile` stage of the same family: `noise`, `fps` cadence, `colortemperature`, `colorchannelmixer`, `eq`, `gblur`, `unsharp`, and clock overlay. `fps` is rebuild-triggering because it also sets the master render cadence; it remains the target cadence for downstream `PostProfile` processing. Other post-only edits re-derive from the existing master without re-rendering and mark affected `review`/`approved` Shots `post_stale` when the derived `PostProfileSpec` hash changes.

- `bitrate_kbps` (`int | null`, `16-20000`, neutral `null`): selects target-rate encoding with `-b:v` and `-maxrate` at the target, `-bufsize` twice the target, and no CRF; it is a rate target rather than a minimum, and `block_artifacts` can hold actual bitrate well below it when its quantizer floor limits a dark or static scene.
- `decimation_pattern` (`str | null`, neutral `null`): accepts 1-16 positive colon-separated source-frame spans for an uneven cadence whose mean must equal `source fps / fps`.
- `noise_model` (`{luma: int 0-100 = 0, chroma: int 0-100 = 0, temporal: bool = true, uniform: bool = true}`, neutral `{}`): adds seeded component noise.
- `chroma_smearing` (`float`, `0-16` storage pixels, neutral `0.0`): blurs chroma horizontally only.
- `block_artifacts` (`float`, `0-1`, neutral `0.0`): raises the `libx264` quantizer floor and weakens deblocking (other codecs are refused).
- `sharpening` (`float`, `0-3`, neutral `0.0`): sharpens luma with 5x5 `unsharp`.
- `grade_white_balance` (neutral `{}`): `temperature_k` (`int | null`, `1000-40000`, neutral `6500`), `red_gain`/`green_gain`/`blue_gain` (`float | null`, `0.25-4`, neutral `1`), `brightness` (`float | null`, `-1..1`, neutral `0`), `contrast` (`float | null`, `0..3`, neutral `1`), `saturation` (`float | null`, `0..3`, neutral `1`), using `colortemperature`, `colorchannelmixer`, and `eq`.
- `overlay_model` (neutral `{}`): overrides an existing PostProfile clock overlay; fields are `camera_id_text` (`str | null`, nonempty printable without control characters, newlines, or leading/trailing whitespace), `clock_epoch` (`int >= 0 | null`), `clock_format` (`str | null`, min length 1, using only `%Y %y %m %d %H %M %S %p %I %b %a %j` plus ASCII letters, digits, spaces, and `/ - : . , [ ] ( )`), `fontsize` (`int 6-96 | null`), `x`/`y` (`int >= 0 | null`), and `placement` (`"in_recording" | "on_playback" | null`).
- `analog_artifacts` (neutral `{}`): optionally activates the pinned, single-threaded `ntsc-rs` (`ntscrs` core crate) v0.9.7 NTSC composite tape stage. Its typed groups default to `null` (off); `{}` enables a group with its non-neutral defaults, and `null` switches a group off:
  - `head_switching`: `height` (`0-24`, default `8`), `offset` (`0-24`, default `3`), `horizontal_shift` (`-100..100`, default `72.0`), `position` (`0-100 | null`), `jitter` (`0-100 | null`).
  - `tracking_noise`: `height` (`0-120`, default `12`), `wave_intensity` (`-50..50`, default `15.0`), `snow_intensity` (`0-1`, default `0.025`), `snow_anisotropy` (`0-100`, default `25.0`), `noise_intensity` (`0-100`, default `25.0`).
  - `vhs`: `tape_speed` (`"SP" | "LP" | "EP" | "none"`, default `"LP"`), `chroma_loss` (`0-100`, default `0.0025`), `edge_wave` (`{intensity: 0-20 = 0.5, speed: 0-10 = 4.0, frequency: 0-0.5 = 0.05, detail: 1-5 = 2}`), `sharpen` (`{intensity: 0-5 = 0.25, frequency: 0.5-4 = 1.0} | null`).
  - `signal`: `composite_sharpening` (`-1..2`, default `1.0`), `luma_smear` (`0-1`, default `0.5`), `phase_error` (`0-100`, default `0.0`), `phase_noise` (`0-100`, default `0.1`), `horizontal_delay` (`-40..40`, default `0.0`), `vertical_delay` (`-20..20`, default `0`), `chroma_lowpass_in`/`chroma_lowpass_out` (`"None" | "Light" | "Full"`, default `"Full"`), `chroma_demodulation` (`"Box" | "Notch" | "OneLineComb" | "TwoLineComb" | "TwoD" | "TwoDAdaptive"`, default `"Notch"`), `input_luma_filter` (`"None" | "Box" | "Notch"`, default `"Notch"`), `field_mode` (`"Alternating" | "Upper" | "Lower" | "Both" | "InterleavedUpper" | "InterleavedLower"`, default `"InterleavedUpper"`), `filter_type` (`"ConstantK" | "Butterworth"`, default `"Butterworth"`), `vertical_chroma_blend` (`bool`, default `false`).
  - `noise`: `composite` (`{intensity: 0-100 = 5.0, frequency: 0-1 = 0.5, detail: 1-5 = 1} | null`), `luma` (`{intensity: 0-100 = 1.0, frequency: 0-1 = 0.5, detail: 1-5 = 1} | null`), `chroma` (`{intensity: 0-100 = 10.0, frequency: 0-0.5 = 0.05, detail: 1-5 = 2} | null`), `snow_intensity` (`0-100`, default `0.00025`), `snow_anisotropy` (`0-100`, default `50.0`).
  - `ringing`: `frequency` (`0-100`, default `45.0`), `power` (`1-10`, default `4.0`), `intensity` (`0-10`, default `4.0`).

These groups stack additively with existing camera effects. `in_recording` clocks/REC are tape-processed; `on_playback` clocks stay crisp at cut assembly. `edge_wave` adds horizontal picture waviness, not audio wow/flutter. PAL colour behavior is not implemented.

Active tape effects require an explicit `sha256:<64 lowercase hex>` executable pin in `CameraProfile.analog_artifacts.ntsc_pipe_sha256` or `PostProfile.pinned_binaries['ntsc-pipe']`. Get the digest from `tools/build_ntsc_pipe.ps1`. If both pins are set, they must match.

### Core Post-Only Fields

Neutral values are the listed defaults:

- `codec` (`str`, default `'libx264'`): selects the output encoder.
- `frame_drop_schedule` (`list[ArtifactScheduleEntry]`, default `[]`): list of `{type: "drop" | "freeze", start_frame: int >= 0, count: int >= 1}` post-decode windows.

### Rebuild-Triggering Fields

Rebuild-triggering fields affect the Blender render and mark dependent reviewable Shots `stale`:

- `camera_mode` (`"cctv" | "non_cctv"`, required, no default): `'cctv'` is a fixed-mount camera that never moves; `'non_cctv'` is an operated camera that may move.
- `field_of_view_mm` (`float > 0`, default `35.0`): camera focal length in millimetres (not an angle). Blender uses a 36 mm horizontal sensor, so 35 mm is a normal full-frame-equivalent lens. Legacy render-semantics-v1 profiles keep their 12 mm default.
- `barrel_distortion` (`float`, default `0.0`): lens distortion coefficient.
- `exposure_ev` (`float`, default `0.0`): render exposure compensation in EV.
- `practical_light_color_k` (`int > 0`, default `3200`): practical light colour temperature in K.
- `practical_light_intensity` (`float >= 0`, default `1.0`): practical light multiplier.
- `monochrome_night` (`bool`, default `false`): monochrome night capture mode.
- `storage_resolution` (`tuple[int, int]`, each `4-65,536`, total at most 100 million pixels, default `[1920, 1080]`): rendered storage width and height in pixels, within Blender 5.2 limits; changing either dimension requires a new master render. Analog/period looks (e.g. `640x480`, `4:3`, `12 fps`) are a deliberate choice, not the default.
- `display_aspect_ratio` (`str`, default `'16:9'`): rendered display aspect ratio; with `storage_resolution`, determines the Blender pixel aspect and final displayed shape.
- `fps` (`float > 0`, default `24.0`): master render cadence in frames per second and target cadence for downstream `PostProfile` processing; must be a positive integer when composed with a `PostProfile`.
- `camera_position` (`tuple[float, float, float] | null`, default `null`): `[x, y, z]` in metres in the Location's coordinates (`build_scene` requires `camera_position` to be set explicitly — no default framing).
- `camera_target` (`tuple[float, float, float] | null`, default `null`): optional `[x, y, z]` aim target in metres (cannot coincide with `camera_position`; when `null`, aims at the centre of the Location's built bounds).
- `camera_mount` (`str | null`, default `null`): descriptive mount label.
- `depth_of_field` (`float > 0 | null`, default `null`): aperture f-stop, e.g. `2.8` for shallow depth of field or `8.0` for more depth. Null disables depth of field.
- `focus_distance_m` (`float > 0 | null`, default `null`): explicit focus plane distance from the camera in metres. Null focuses on the resolved `camera_target` (distance from the camera to the aim target, including the Location bounds-centre fallback). A Shot's own `focus_distance_m` takes precedence. Changing these fields requires rebuilding the scene and rendering again.

## Worked Example: Adding a Camcorder Date Stamp to `consumer-2002`

`consumer-2002` has no clock overlay on its seeded `PostProfile`, and `CameraProfile.overlay_model` can only override an existing `PostProfile` clock overlay. To add a date/time stamp that works with `consumer-2002`, create a new `PostProfile` with `pipeline_create_post_profile` (e.g. `profile_name: "consumer-2002-dated"`), then set `Shot.post_profile` (or `Project.output_profile`) to `"consumer-2002-dated"`:

```json
{
  "post_profile": {
    "name": "consumer-2002-dated",
    "semver": "0.1.0",
    "pinned_binaries": {
      "ffmpeg": "<copy exact value from seeded post_profiles/consumer-2002.json>"
    },
    "stages": [
      {"name": "resample", "filter": "scale", "params": {"w": 640, "h": 480, "flags": "bicubic"}},
      {"name": "decimate", "filter": "fps", "params": {"fps": 30}},
      {"name": "restructure", "filter": "select", "params": {"from_schedule": "drop+freeze"}},
      {"name": "clock_timebase", "filter": "setpts", "params": {"from_schedule": "clock"}},
      {
        "name": "overlay_clock",
        "filter": "drawtext",
        "params": {
          "element": "clock",
          "camera_id": "TAPE 01",
          "clock_epoch": 1034640000,
          "fontsize": 16,
          "x": 8,
          "y": "h-24"
        },
        "composite_stage": "in_recording"
      },
      {"name": "output_timebase", "filter": "setpts", "params": {"timebase": "1/output_fps", "pts": "N"}},
      {"name": "sensor_noise", "filter": "noise", "params": {"alls": 24, "allf": "t+u"}, "seed_source": "shot_degrade_seed"}
    ],
    "overlay": {
      "camera_id": "TAPE 01",
      "clock_epoch": 1034640000,
      "fontsize": 16,
      "font_relative": "assets/fonts/overlay.ttf",
      "x": 8,
      "y": "h-24",
      "placement": "in_recording"
    },
    "encode": {"preset": "medium", "crf": 30, "pix_fmt": "yuv420p", "threads": 1}
  }
}
```

Rules this example satisfies:
- `pinned_binaries.ffmpeg` must match the installed `ffmpeg -version` output normalized with no trailing newline (identical to the seeded `post_profiles/consumer-2002.json` value).
- `overlay.font_relative` accepts any safe project-relative font path. `assets/fonts/overlay.ttf` is the default font installed by `create_project` or `install_default_overlay_font`; other licensed fonts may be used.
- The `drawtext` stage must sit between `clock_timebase` and `output_timebase`, and its `camera_id`, `clock_epoch`, `fontsize`, `x`, `y`, and `composite_stage` must match `overlay`. Use `"on_playback"` in both places for a crisp playback-layer clock instead of `"in_recording"`.
- To customize `clock_format` (such as `"%Y-%m-%d %H:%M:%S"`), set `overlay_model.clock_format` on a `CameraProfile` created from `consumer-2002` (`PostProfile.overlay` itself does not take `clock_format`).
