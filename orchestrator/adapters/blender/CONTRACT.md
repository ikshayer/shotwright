# Blender adapter contract

## Scene inputs

`scene.py` contains frozen Pydantic scene/request models and deterministic planning. It
does not import `bpy` or perform filesystem I/O. `SceneSpec` describes shot props,
lights, materials, camera direction and animation. A `RenderRequest` is bound to a
hash-verified `LocationStructureBinding` and, for rendering, to the saved shot-scene
blend and its SHA-256 plus the scene receipt path and checksum. Placed asset and texture
bindings carry their registered asset identity, project-relative path and checksum as
captured when the job is accepted.

`build_scene_plan()` refuses a request without a successful structure build. Analytic
camera checks apply only to authored placement envelopes. Blender evaluates structure
collision, visibility, figure intersection and declared occlusion against real geometry
during `build_scene`.

## Location structure builds

`LocationBuildAdapter` runs the Location's inline Blender Python script using the
Windows AppContainer launcher in `appcontainer.py`. The adapter stages declared inputs
and per-run writable folders, grants access only to the staged folders and configured
Blender installation, and launches Blender with `--background --factory-startup
--disable-autoexec`. The persistent AppContainer profile retains NVIDIA caches. The
The build runs until completion or cancellation; the AppContainer remains the machine and
data boundary. There is no memory limit.
Non-Windows hosts fail closed.

The sandbox worker produces a standalone structure `.blend`, JSON report and EEVEE
preview images. Reports include evaluated object bounds and triangle counts, material
and light summaries, overall bounds, logs and script traceback. Outputs are copied
through `ProjectRoot` and recorded by the existing versioned `GenerationRun` receipt.
Build scripts receive only `shotwright_location.asset_path(asset_id)` for declared
assets. A `.blend` input must be appended with `bpy.data.libraries.load(..., link=False)`;
external libraries and unpacked file-backed images fail the build.

## Building and rendering a shot

`BlenderAdapter.assemble_scene()` opens the verified structure blend and uses
`SharedBase` to create or reuse the immutable Location static base. The base includes
Location placements, material overrides and environment. Its key includes Location
version, structure receipt, static asset identities and Blender/worker identities; it
does not include shot camera or episode identity. Execution uses those accepted bindings
and checks their pinned files against their recorded hashes; it does not re-resolve the
current Location or asset heads.

The worker adds shot anomaly, figure and camera, runs BVH-based geometry checks for each
rendered camera pose, then saves a hash-verified shot `.blend` and a sidecar receipt.
Preview and master rendering reopen that saved scene with auto-execution disabled.
Rendering a missing or hash-mismatched pinned scene receipt or input file fails before
Blender starts and names the file. A queued request can finish against its retained Shot,
Location, build and asset versions after later revisions; the existing dependency
invalidation leaves the current Shot stale when those inputs no longer apply.
Shot-scene builds and renders are not AppContainer-sandboxed in this change.

## Process and artifact rules

- Every project write passes through `ProjectRoot`; output paths are project-relative in
  receipts and resolved only through the containment helper.
- Blender scripts run without a shell. Stdout/stderr go to contained logs. Failures
  retain bounded diagnostic tails and use the existing `JobErrorKind` taxonomy.
- Saved `.blend` files have compression and automatic scripts disabled and must not
  depend on external libraries or unpacked images.
- Builds use deterministic seeds derived from their version-bound script and asset
  hashes where Blender APIs allow it. Blender build, driver, GPU and custom API behavior
  may still change bytes or pixels.
