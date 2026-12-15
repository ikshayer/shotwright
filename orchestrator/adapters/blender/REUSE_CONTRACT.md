# Shared Location base contract

`SharedBase` is created and consumed by `build_scene`. It stores the immutable
Location-level structure, placements, material overrides and environment. Shot-specific
anomaly, figure, camera, lighting response and animation are applied to a copy after the
base is opened.

The cache key is SHA-256 over the Location ID and version, structure build run/path/hash,
static scene and asset identities, worker source hash, and Blender executable hash. It
does not include Episode ID, Shot ID, camera pose, or shot timing. A change to any static
input yields a new key and retains the prior base and receipt.

On a cache miss, Blender opens the hash-verified structure `.blend`, adds Location static
inputs, packs dependencies, and saves a candidate base. The supervisor verifies the
candidate and publishes its immutable `.blend` and JSON receipt through `ProjectRoot`
using exclusive creation. A concurrent winner is reused only when its hash matches.
On a cache hit, Blender opens the receipt-bound base with auto-execution disabled and
checks its identity and packed dependencies.

Before publishing a newly built base, the supervisor reloads the Location and confirms
its version still matches the request. Stale builds do not publish a current receipt.
Shot-scene sidecars bind the saved scene blend to the exact Location structure build;
render operations verify the sidecar and blend hash before reopening the saved scene.

The worker stores structure mesh names in the static base so BVH visibility evidence can
distinguish actual Location surfaces from visible placed props. Structural collision,
camera visibility, figure intersection, and named PartialOcclusion ray checks run in
Blender against evaluated meshes. Analytic placement-envelope checks remain for
registered prop placements.
