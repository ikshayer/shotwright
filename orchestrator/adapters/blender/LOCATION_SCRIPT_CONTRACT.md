# Script-built Location contract

A Location describes any interior or exterior place. Its inline Blender Python
`build_script` (UTF-8, maximum 256 KiB) creates the structure, materials, and practical
lights. Geometry uses metres, Z up, and a floor or ground datum at Z=0. The script names
the origin landmark in a source comment. It creates no cameras, figures, anomalies,
furniture, soft or organic props, or shot animation. Props come from the asset tools and
are positioned through `AssetPlacement`.

`structure_asset_ids` is the allowlist of registered models, textures, and HDRIs that the
script may read. The sandbox exposes only `shotwright_location.asset_path(asset_id)` for
those staged assets. `placements`, `material_overrides`, and `environment` remain separate
Location inputs. Material override names must exist in a successful structure report
whose script and bound-asset hashes match the current Location.

## Ownership and reuse

A Location embedded in `Script.scenes` is a blueprint owned by that Script and Episode.
Derivation creates or revises only those blueprints. A standalone Location has no owner.
Using an existing Location from another Script or a standalone Location requires an
explicit `{"reuse_location_id": "..."}` reference; derivation never revises a reused
Location. Revising a Location invalidates dependent Shots across Episodes.

## Structure build

`build_location` asynchronously builds the Location version current when accepted in a
capability-free Windows AppContainer, using Blender background mode, factory startup, and
auto-execution disabled. Later revisions do not change that request; the receipt records
whether its version was current at completion. It requires the Blender and Location
sandbox readiness stages. The persistent
profile retains NVIDIA caches; the default wall-time limit is 900 seconds and there is no
memory limit. The author process can write only to its staging work/config/temp area. After
it exits, the host checks the author folder for reparse points, opens `structure.blend`
without following links, verifies it is a regular single-link file whose final path stays
inside that folder, and copies only that file into a fresh inspection-input folder. The
build is rejected if the author folder contained any reparse point. A fresh inspector
process receives read-only access to the copied `.blend` and write access only to its own
host-created inspection output/config/temp area. The author folder is removed with
reparse-point-safe deletion; it is never recursively re-ACL'd. Blender installation access
is read-only. All sandbox-readable inputs are written once before their AppContainer grant
and never rewritten afterward. Non-Windows builds fail closed.

The author process's stdout, stderr, and traceback are diagnostics only. The trusted
inspector opens the copied `.blend` with auto-execution disabled. Inspection and downstream
scene building call the same `.blend` safety policy: it rejects linked libraries, external
or missing files, sequencer media, mesh-cache paths, external REPLAY fluid-cache
directories, scene-assigned compositor node groups, file-writing and shader-script nodes,
disk physics caches, drivers, and run-marked text blocks. Node and driver scans include
material, world, light, and node-group trees, including light shader trees. Declared assets
must be packed; an un-packed dependency under temporary Location staging is rejected.
The inspector then writes the authoritative report and 640x360 EEVEE previews.
The plan view cuts geometry above 2 m and includes a neutral flat-lit preview. Requests
may provide up to six custom views. Shotwright fully decodes and size-checks the PNGs,
copies accepted outputs through `ProjectRoot`, and records script, input-asset, and output
hashes in the versioned `GenerationRun` receipt.

## Shot build

`build_scene` requires a successful hash-verified structure build for the current Location
version when accepted. It opens that pinned structure, applies placements, material overrides, and environment,
then adds shot-specific content and camera through the shared-base path. Blender checks
structure visibility and camera/figure/anomaly geometry against evaluated meshes. For
each connected mesh component, camera and figure containment uses a deterministic set of
well-spread rays. With a ray directed from the test point to its first surface hit, the
face is front-facing when its normal points toward the ray origin and back-facing when its
normal points away. It samples 16 deterministic, well-spread Fibonacci-sphere directions;
at least 9 first-hit back faces count as inside solid material. Misses and front faces
count against the vote. Open or otherwise ambiguous components, such as a ground plane
seen from above, do not count as solid material when they fail to reach that threshold.
This lets a camera occupy the traversable side of an inward-facing room shell while
rejecting a camera embedded in a thick outward-facing wall or column. Analytic checks
remain for placed-asset envelopes and figure framing. Transparent or transmissive
placed-object faces are recorded as visible but do not block structure-visibility rays.
A later Location revision does not invalidate an accepted build request: the result stays
bound to its original Shot and Location versions, and the existing dependency invalidation
keeps the current Shot stale. Shot renders reopen the saved, hash-verified shot scene with auto-execution disabled.
Shot-scene builds and renders are not AppContainer-sandboxed.

A scene is current when its Location version and structure SHA-256 match the current build;
completion, invalidation and render composition all apply this one rule. A rebuild that
produces identical bytes leaves scenes valid and renderable. The build run id is provenance:
a render pins the structure files of the run its scene was built from.

`setup_status` checks platform APIs and Blender-directory read/execute access without
creating profiles or changing ACLs. A first build creates the persistent profile. If the
Blender directory lacks AppContainer access, readiness reports the one-time `icacls`
command for the operator to run.
