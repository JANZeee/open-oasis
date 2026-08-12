# H9-C result — placed-state visual-training readiness

Status: `NO_GO_H9C_PLACED_VISUAL_TRAINING`
Scope: read-only Train-data and prior-result audit. No OASIS/VAE invocation and no training.

## What passed

H9-B is structurally usable as a lifecycle dataset: all six Train episodes have 280 ticks, at least 138 RGB observations, exact `destroy@160 → place@170` events, and target voxel states:

`v000 = target material; v001 = air; v002 = target material`.

Thus RGB, State Spine events, and versioned sidecars agree.

## Why training is blocked

The new H9-B coverage audit has only `0.623` mean resolved coverage over the relevant centre-return footprints, below the predeclared `0.80` threshold; some scenes are below `0.60`. Historical radius-32 evidence already showed that simply enlarging a static voxel cube cannot close this gap. Separately, the latest formal v7 Visual Coupler Dev selection is `NO_GO_V7_DEV` and selected no checkpoint; H7 local reprojection also failed its outside-mask locality gate.

Starting a placed-state Coupler run now would therefore conflate insufficient de-occlusion information with a new model claim. It is not justified.

## Next action

Collect RGB-aligned **CPU ray-depth** for the existing six Train break/place trajectories. This is the smallest evidence-supported addition: its macOS feasibility has already passed in P13-H5, and it directly describes visible background surfaces where static sidecars exit the map. It remains supervision/conditioning only, never a traditional final-frame overlay.
