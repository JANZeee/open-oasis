# H11 causal geometry-indexed noisy-map diagnostic

**Status:** `NO_GO_H11_NOISY_MAP_TRAIN_GATE`
**Date:** 2026-08-10
**Scope:** Train-only routing and mechanism gate; H11 Dev and Test were not read.

## Question

After the reference-free Visual Coupler diagnostic failed, can a zero-parameter,
version-selected, read-only local visual map improve the already-destroyed
background during a small causal yaw turn? This is not a retry of clean-x0
transport: the map is injected at the matching DDIM noise level before frozen
OASIS predicts each denoising step.

## Locked mechanism

For each accepted r4 H11 Train episode, the only source is the observed,
destroyed State Spine v1 anchor at `t168`. It precedes all evaluated outputs
`t178`, `t180`, and `t182`. The source is pose-warped under the authoritative
pure-yaw camera delta, VAE encoded once, and then used only in the analytic
tombstone aperture:

```text
z_map,t = sqrt(alpha_bar_t) * z_map,0
        + sqrt(1 - alpha_bar_t) * epsilon_map
x_t <- x_t + M * (z_map,t - x_t)
```

`epsilon_map` is independently seeded once per output frame and remains fixed
across that frame's 10 DDIM steps. `M` is the continuous analytic target ROI
intersected with projective validity and a State Spine v001-sidecar ray gate
that resolves only mapped static surfaces. Its largest coverage was
`0.0354731`, below the fixed `0.038733` locality cap.

The experiment has no Visual Coupler, WorldMem, old clean-x0 reference,
adaptive scope, recursive map writes, training, Dev/Test input, or generated
reference-bank writes. Query RGB is opened only after all paired OASIS and
map rollouts finish, for scoring.

## Required checks

| Check | Result |
| --- | --- |
| Frozen OASIS / VAE | pass |
| Trainable parameters | 0 |
| Queued zero-map RGB neutrality | 18/18 frames bitwise |
| Queued zero-map latent neutrality | 18/18 frames bitwise |
| All masks within local cap | pass |
| Mean mask-outside paired change ≤ 1/255 | `0.00148137` / pass |
| Test accessed | false |

The tensor-level sampler contract also passed in
`test_noisy_map_reference.py`: disabled identity, q_t formula, and mask-outside
bitwise preservation.

## Fixed Train result

| Metric | Frozen OASIS | Noisy-map | Result |
| --- | ---: | ---: | --- |
| Mean RGB ROI MAE (18 queries) | `0.0508402` | `0.0498620` | **1.924% reduction** |
| Queries with ROI improvement | — | `14 / 18` | 77.8% |
| Mean mask-outside paired RGB change | — | `0.00148137` | below `1/255` |
| Maximum map-mask coverage | — | `0.0354731` | below local cap |

The pre-registered Train gate required at least **5% mean ROI reduction**,
improvement on at least two thirds of queries, and no material mask-outside
change. The second and third requirements passed; the primary 5% effect-size
requirement failed. Scene-level mean ROI changes were heterogeneous:
`+1.621%`, `+0.335%`, `+4.758%`, `+1.733%`, `-0.172%`, and `+3.424%`.

Therefore the result is a **NO-GO** for this one fixed local noisy-map sampler.
It demonstrates that the strictly local pre-forward mechanism is implementable
and neutral when disabled, but does not produce a strong enough visual effect
to justify opening Dev or sweeping strength, mask shape, or noise seeds.

## Interpretation and boundary

This result does **not** invalidate the State Spine logic contract, the clean
r4 data, or all reference-conditioned approaches. It rules out only this
specific setting: one t168 same-session destroyed RGB anchor, pure-yaw VAE
warp, fixed strength `1.0`, a small analytic aperture, and DDIM10 sampling.

Even a successful result would have been only a *causal, same-session,
reference-conditioned local visual-memory diagnostic*, not independent visual
generalization, learned persistence, or full 3D memory. Because the fixed
Train gate failed, H11 Dev remains untouched for this mechanism.

## Artifacts

- Machine-readable report:
  `outputs/state_spine_h11_noisy_map_train_r4/report.json`
- Per-scene contacts and paired three-frame videos:
  `outputs/state_spine_h11_noisy_map_train_r4/`
- New sampler hook: `oasis_engine.py::set_next_noisy_map_reference`
- Unit test: `test_noisy_map_reference.py`
- Driver: `run_state_spine_h11_noisy_map_sampler.py`

## Decision

Do not tune this mechanism further on the same data. The next visual-memory
attempt, if pursued, needs a separately collected reference/evaluation design
with cleaner post-event anchors and multiple causal view anchors; it must be a
new protocol rather than a hyperparameter continuation. In parallel, the
strong current deliverable remains the exact State Spine ground
destroy/place/inventory contract, while visual interaction claims remain
strictly limited by the two documented H11 NO-GO results.
