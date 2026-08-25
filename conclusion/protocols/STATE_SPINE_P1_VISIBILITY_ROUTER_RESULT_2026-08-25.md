# P1 conservative voxel-correspondence router — result

Date: 2026-08-25
Status: `NO_GO_P1_CONSERVATIVE_VOXEL_ROUTER_DEV_GATE`

## Fixed hypothesis

The H15 map's coarse centre-ray surface gate may transport reference evidence
through partially visible or source-occluded latent tokens. P1 changes only the
map support: a token is transported only when at least 75% of its fixed 4×4
analytic-aperture samples reach the same first solid voxel from the selected
Dev-R source camera and the Dev-E State-Spine query camera. Partial tokens are
left to frozen OASIS; no Visual Coupler or learnable parameter is active.

## Boundary and scope

- Dev-R RGB/reference sidecars and Dev-E nonvisual camera/state metadata were
  allowed during generation.
- Dev-E RGB was opened only after all `36` rows and all
  conditions were written and hashed.
- This is a reused fixed-scene development diagnostic, not a sealed Test,
  generalization, continuous-rollout, or learned-memory result.
- OASIS and VAE stayed frozen; Visual Coupler was disabled.

## Main destroyed-state result

Current-map inner 0–5px MAE: `0.046764`
Voxel-router inner 0–5px MAE: `0.048847`
Relative reduction: `-4.45%`

The pre-registered gate required at least 5% improvement in destroyed inner
boundary MAE for at least 3/4 seed-averaged yaw queries, no more than 2%
degradation of intact/placed ROI and inner-boundary error, far-outside paired
change at most 1/255, and every implementation/locality control to pass.

## Full fixed Dev diagnostic

Seed means are first aggregated within each of the four fixed yaw endpoints;
the table below then reports their pooled descriptive mean. This is a reused
fixed-scene Dev diagnostic, so it is not a statistical generalization claim.

| Lifecycle | Route | ROI MAE | Inner 0–5px MAE | Change vs. current map |
| --- | --- | ---: | ---: | --- |
| v0 intact | current map | 0.037656 | 0.055827 | baseline |
| v0 intact | voxel router | 0.037656 | 0.055827 | identical |
| v1 destroyed | current map | 0.045180 | 0.046764 | baseline |
| v1 destroyed | uniform mass control | 0.045295 | 0.046934 | small regression |
| v1 destroyed | voxel router | 0.047066 | 0.048847 | ROI +4.20%; inner +4.45% worse |
| v2 placed | current map | 0.037687 | 0.056215 | baseline |
| v2 placed | voxel router | 0.037687 | 0.056215 | identical |

For `v1`, only one of four seed-averaged yaw endpoints improved in inner-boundary
MAE; none improved in ROI MAE. The router's far-outside paired change was
`0.000340` (about `0.087/255`), below the `1/255` cap. All generation-boundary,
zero-map RGB/latent neutrality, paired frozen-baseline parity, and per-DDIM
outside-lock checks passed.

## Interpretation supported by P1

The original current map was already geometrically consistent for the intact
and placed endpoints, so the more conservative route made no change there.
For destroyed endpoints, it removed a small number of partially supported
tokens; the matched uniform-mass control was much less harmful than spatial
removal. Thus the observed regression is not explained by weaker total map
alpha alone: at the current 18×32 latent resolution, those partial background
tokens still carry useful reference evidence. This rejects the narrow
hypothesis that harder voxel-correspondence pruning will resolve the seam.

P1 does **not** prove that exact Minecraft geometry is useless, nor that a
future geometry-aware model cannot help. It only closes this zero-parameter,
binary-token routing change on the current frozen OASIS/H15 endpoint route.

## Follow-on decision

Do not scan the agreement threshold, token erosion, map strength, epsilon, or
DDIM schedule after this Dev result. Together with P0 (the VAE compositing
barrier) and H15 (the weak learned boundary residual), the appropriate current
decision is to preserve the fixed-scene reference-routing result and retain
the Visual Coupler as a negative ablation. Any future visual-method branch
must be a newly pre-registered design with richer multi-view/visibility data
and a distinct geometry representation, not a variation of this mask.

## Decision

`NO_GO_P1_CONSERVATIVE_VOXEL_ROUTER_DEV_GATE`.  Full machine-readable metrics, controls, and per-query rows are
in `outputs/state_spine_p1_visibility_router_dev_r2/report.json`.  The visual comparison is
`outputs/state_spine_p1_visibility_router_dev_r2/p1_visibility_router_dev_contact.png`.
