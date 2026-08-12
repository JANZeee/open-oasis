# H10-F result — reference-free grounded completion

Status: `NO_GO_H10F_DEV_GROUND_COMPLETION`

## Question

Now that H10 supplies a real visible grass surface after destruction, can a
small Visual Coupler learn local background completion from surrounding OASIS
tokens and the authoritative State Spine state alone — without any external
latent reference transport?

## Fixed training contract

- Training data: H10's six Train-only grounded break/place captures.
- Cache: 18 frozen-VAE records (six each intact, destroyed, re-placed), no
  reference bank.
- Model: `MaskAwareTokenMixingInvariantSpatialStateAdapter` / Visual Coupler,
  160,593 trainable parameters (<1M).
- OASIS and VAE: frozen.
- Optimisation: 96 fixed updates, fixed seed/schedule, DDIM x0 supervision at
  timesteps 299 and 99; no hyperparameter selection on Train metrics.
- Dev evaluation: the H10 Dev pilot's destroyed state, three fixed noise seeds,
  adapter-disabled baseline versus the trained Coupler.
- Pass rule: both mean ROI x0 MSE and mean decoded RGB ROI MAE improve by at
  least 1%.

## Integrity checks

H10-C passed all data gates.  Mean resolved coverage was `0.9808` (H9-C:
`0.6229`).  VAE cache round-trip MAE was at most `0.0372`.  Zero gate and zero
mask were bitwise neutral for both latent and RGB, and no frozen OASIS/VAE
parameter received a gradient.

## Results

The Train proxy changed only slightly:

| Metric | Adapter disabled | H10-F train endpoint | Change |
| --- | ---: | ---: | ---: |
| Destroyed Train ROI x0 MSE | 1.46161 | 1.46001 | −0.109% |

The independent Dev result does not meet the pass rule:

| Metric (3 seeds) | Adapter disabled | H10-F Coupler | Relative change |
| --- | ---: | ---: | ---: |
| ROI x0 MSE | 1.28235 | 1.28025 | −0.164% |
| ROI RGB MAE | 42.21998 | 42.22236 | **+0.006%** |

The Dev contact sheet is a diagnostic one-step x0 image, not a final DDIM
demo; both generated columns are intentionally noisy.  Its purpose is the
controlled A/B comparison, which shows no visible qualitative benefit.

## Conclusion

The new grounded data **does** solve the prior static-geometry coverage gate,
but it does **not** make reference-free one-step local completion effective
under this small Coupler and fixed budget.  Do not tune the same loss weights,
learning rate or kernel size further.

The evidence instead supports a future, separately preregistered route:
train/evaluate in a true short DDIM rollout context with an explicit causal
State Spine memory input, then compare against both no-memory and transport
only.  That is a different algorithmic hypothesis, not an H10-F retry.

## Artifacts

- Readiness: `outputs/state_spine_h10c_ground_readiness_audit/report.json`
- Train cache: `outputs/state_spine_h10_ground_train_cache/report.json`
- Fixed 96-update run: `outputs/state_spine_h10f_ground_completion_main/report.json`
- Unselected checkpoint: `outputs/state_spine_h10f_ground_completion_main/visual_coupler.pt`
- Independent Dev A/B: `outputs/state_spine_h10f_ground_completion_dev/report.json`
- Dev diagnostic contact: `outputs/state_spine_h10f_ground_completion_dev/dev_contact.png`
