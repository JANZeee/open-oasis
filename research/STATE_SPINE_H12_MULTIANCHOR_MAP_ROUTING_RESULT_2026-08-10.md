# H12 multi-anchor reference routing: clean source improves ROI, locality remains NO-GO

**Date:** 2026-08-10
**Status:** `NO_GO_H12_MULTIANCHOR_MAP_ROUTING_TRAIN_GATE`
**Scope:** one fixed real-Minecraft ground scene (`p4_t00/right`), separate
world-reset reference and evaluation trajectories, four small-overlap yaw
queries for each interaction state. This is not a Dev/Test generalization
result and not learned 3D memory.

## Motivation

H11's same-trajectory destroyed source at tick 168 still contained breaking
particles. Its otherwise well-isolated noisy-map sampler improved Train ROI by
only 1.924%, below the 5% gate. H12 collected two clean independent sessions:

- **R** owns immutable reference RGB/voxel anchors at yaw
  `[-12,-6,0,+6,+12]`;
- **E** owns only scoring RGB at interleaved yaw `[-9,-3,+3,+9]`.

The R/E raw-data gate passed before this experiment. E RGB was not encoded or
selected as a reference; it was opened only after all paired generations had
finished.

## Locked mechanism

For each E query, State Spine selected an R anchor with the same object
lifecycle version and a deterministic nearest yaw residual of `+3°`. The R
RGB was pure-yaw warped once, VAE-encoded with the frozen VAE, and injected as
a noise-level-matched local DDIM condition:

```text
x_t <- x_t + M * (sqrt(alpha_t) * z_map + sqrt(1-alpha_t) * epsilon_map - x_t)
```

`M` is the analytic State Spine target ROI times the one-warp valid footprint
and a bounded R-sidecar surface gate. Map coverage stayed in `2.798–3.109%` of
the latent grid, below the predeclared `3.8733%` cap. The sampler uses ten DDIM
steps; OASIS/VAE are frozen; Visual Coupler, WorldMem, clean-x0 replacement,
generated-bank writeback, training and Test access are all disabled.

Controls were paired fixed-seed frozen OASIS/no local map and the same queued
map with a zero mask. The zero-mask RGB and latent outputs were bitwise equal
for all eight queries.

## Result

| State | Queries | Frozen OASIS ROI MAE | Noisy-map ROI MAE | Relative reduction | Queries improved | Mean mask-outside paired change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| destroyed (v1) | 4 | 0.05025 | 0.04460 | **11.24%** | 4/4 | 0.00331 |
| placed (v2) | 4 | 0.08024 | 0.05469 | **31.84%** | 4/4 | 0.00466 |

The fixed gate required, for both states: at least 5% mean ROI improvement,
at least 3/4 improved queries, and mean mask-outside paired change at most
`1/255 = 0.00392`.

- Both destroyed and placed states pass the ROI and improvement-count tests.
- Destroyed passes the locality threshold.
- **Placed fails locality** (`0.00466 > 0.00392`), so the overall result is
  formally **NO-GO**.

The visual contact sheet confirms that the local object/background state is
substantially closer to the correct state. The failure is not a missing state
signal: local noisy-latent conditioning still perturbs pixels outside the
authoritative aperture through the frozen denoising network, especially for
the placed target.

## Interpretation and decision

This result cleanly separates two factors that were entangled in H11:

1. a clean, lifecycle-matched immutable reference bank is materially better
   than the particle-contaminated same-trajectory source; and
2. the current pre-forward noisy-map sampler does not guarantee strict
   locality, even with a roughly 3% authoritative mask.

No post-hoc strength, mask, epsilon, or anchor-selection sweep is permitted.
The current sampler line is closed as a strict visual-control route. Its
positive ROI effect may be cited only as fixed-scene, reference-conditioned
routing evidence; it must not be described as general memory or visually
isolated object control.

The practical fallback remains the verified State Spine break/place contract
with a nonvisual frozen-OASIS control. A future visual line must introduce a
new mechanism with an explicit locality guarantee, rather than a variant of
this sampler.

## Artifacts

- Raw R/E audit: `outputs/state_spine_h12_reference_eval_pilot/report.json`
- Machine-readable routing report:
  `outputs/state_spine_h12_multianchor_map_r2/report.json`
- Contact sheet:
  `outputs/state_spine_h12_multianchor_map_r2/h12_multianchor_routing_contact.png`
- Paired short videos: `outputs/state_spine_h12_multianchor_map_r2/`

Two earlier empty H12 routing output directories are retained as operational
failure evidence only: the first had a missing report timer; the second exposed
two pre-run control issues (baseline map construction and a double-warped
validity mask). Neither produced a report and neither is used as an experiment
result.
