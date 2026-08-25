# Visual-method decision after P0 and P1

**Date:** 2026-08-25
**Decision:** close the current H12/H13/H15 local-map / small-Coupler variant
family; preserve its positive and negative evidence for the paper.

## Evidence added after the previous convergence plan

| Experiment | Fixed question | Result | Consequence |
| --- | --- | --- | --- |
| P0: H15 Train-only VAE compositing barrier audit | Is the seam primarily a local latent-compositing / codec problem? | Pixel-composite/re-encode gives a strong train-only boundary signal, but raw encoding spills outside the local region; relocalization loses the useful signal. | A simple local pixel/latent compositing repair is not a deployable strict-locality mechanism. |
| P1: conservative voxel-correspondence router | Does harder per-token source/query visibility pruning fix the destroyed seam? | All information-boundary and locality controls pass, but destroyed ROI/inner MAE are 4.20%/4.45% worse than the current map. | Do not scan thresholds, erosion, mask strength, or DDIM schedules in this router family. |

P1 is informative because the geometry itself was healthy on Train-RQ: mean source/query
sample correspondence was 91.3% for destroyed frames, with 17 trusted tokens on average.
The failure is therefore not a trivial projection-coordinate bug or an absence of
geometric support.

## What is now supported

1. Version-matched local visual references can improve fixed-scene OASIS endpoint
   fidelity (H12/H13), and wrong lifecycle references are harmful.
2. Strict two-stream locking can contain latent changes outside the intended local
   region, but this does not by itself make the decoded boundary natural (H13).
3. The current 238,914-parameter Visual Coupler is safe/local but has no meaningful
   independently demonstrated boundary-repair contribution (H15).
4. More conservative binary geometry routing does not repair the destroyed boundary
   in the current 18×32 frozen-VAE latent representation (P1).

## What is not supported

- That Visual Coupler has learned general de-occlusion, object persistence, or 3-D memory.
- That lowering map support or increasing geometric strictness is a reliable improvement.
- That a larger version of the same Coupler/loss/kernel/mask recipe would solve the problem.
- Continuous off-screen return consistency or broad cross-scene generalization.

## Current stopping rule

Do **not** run additional variants of the existing local map/Coupler design:

- no map-strength, epsilon, threshold, erosion, dilation, or DDIM-step sweeps;
- no H15 loss/gate/kernel/width/update-count sweep;
- no use of the existing Dev or sealed Test data to select another variation;
- no claim that the current demo is continuous autoregressive memory.

## Recommended project action

For the present paper-sized project, proceed to evidence consolidation:

1. Keep State Spine's real Minecraft break/place/inventory contract benchmark as
   the principal positive system result.
2. Present H12/H13 as fixed-scene reference-conditioned endpoint evidence, with
   their locality/boundary caveats.
3. Present H15 and P1 as transparent negative ablations that delimit the current
   small-Coupler and local-routing approach.
4. Retain the canonical HUD demo as an interaction storyboard, explicitly not a
   continuous rollout claim.

If a future visual-method project is funded separately, it should begin from a
new data/model contract: multi-view source observations with reliable per-pixel
depth/instance correspondence and a representation that can harmonize content
across latent boundaries. That would be a new pre-registered research branch,
not a continuation of P1/H15 tuning.
