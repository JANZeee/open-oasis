# 2026-07-29 Visual Coupler v8 Stage 5P--5X worklog

## Objective

Continue the Train-only destroyed-state de-occlusion study without relaxing
observed gates, touching Dev/Test, unfreezing OASIS/VAE, or adding workflow
infrastructure. The immediate questions were:

1. whether Stage-5O's visually plausible target survives an independent
   structure/style metric on an unused Train timepoint;
2. whether the frozen 18 x 32 latent/VAE path can express it;
3. whether existing paired Train RGB can instead provide genuinely
   OASIS-styled destroyed supervision;
4. whether the unchanged tiny residual head can learn that supervision.

## Stage 5P: independent structure/style confirmation

Protocol was locked before generating tick318 candidates. Low-pass structure
and Sobel layout were scored against harmonized destroyed Train RGB, while
high-frequency RMS and total variation were scored against current Sparse
OASIS context.

Result: `PASS_V8_STAGE5P_STRUCTURE_STYLE_CONFIRMATION`.

- 5/6 scenes passed; t02 and t03 both passed.
- t03 low-pass structure improved 45.11% and edge error improved 12.15%.
- t05 failed only the locked texture-TV ratio (0.6206 versus minimum 0.65).
- visual inspection found no structural failure in t05.

An implementation-only status bug initially reported NO_GO because the
metadata value `sealed_test_accessed: false` was incorrectly placed inside an
`all(checks.values())` gate. The key was corrected to
`test_remained_sealed: true`; generated frames, metrics, target construction
and thresholds were unchanged.

## Stage 5Q--5R: frozen-VAE realizability

Stage 5Q optimized an ephemeral bounded local delta for t00/t02/t03 against
the unchanged frequency target. t00/t02 passed. t03 improved target ROI 68.39%
and low-frequency structure 33.16%, but boundary improved only 6.71% and edge
error worsened 6.11%. Result: numeric and visual `NO_GO`.

Stage 5R changed only one variable: a fixed 0.5 low-frequency Sobel loss.
It improved t03 edge change from -6.11% to -2.14%, but t03 boundary remained
below gate (8.32% versus 10%) and t00 boundary regressed from 17.47% to 7.03%.
No further loss stacking was justified.

This excluded the claim that the target direction was completely impossible
for the frozen VAE, but showed that Minecraft/OASIS target mismatch and narrow
material boundaries made the hybrid target unnecessarily difficult.

## Stage 5S: aligned OASIS-style teachers

Existing Train records contain paired intact/destroyed Minecraft frames at
identical cameras. Frozen original OASIS was run from each prompt with the same
noise. The destroyed-prompt output was accepted only when it stayed aligned
outside the State Spine support.

Result: `PASS_V8_STAGE5S_ALIGNED_OASIS_TEACHER_AUDIT`, 12/12.

- expanded-outside intact/teacher MAE: 0.222--0.743;
- teacher/Sparse outside MAE: 0.263--0.951;
- estimated translation: 0.006--0.031 pixels;
- every teacher was closer to destroyed than intact RGB inside ROI;
- t03 retained the correct alternating wall structure.

These are Train-only teachers. They are not inference references and cannot be
used as independent evaluation targets.

## Stage 5T: bounded local teacher transport

The same-noise teacher minus Sparse latent delta was clipped to +/-2.5 and
applied only inside the existing full support.

Result: `PASS_V8_STAGE5T_LOCAL_TEACHER_TRANSPORT`, 12/12.

- teacher ROI improvement: 97.82--99.17%;
- teacher boundary improvement: 84.57--95.98%;
- outside change: 0.104--0.199;
- maximum clipped fraction: 0.13% in this 12-pair audit;
- delta was exactly zero outside support.

Visual output is almost indistinguishable from the full OASIS teacher. The
t03 stripe failure and the large smooth rectangle are absent. This is the
strongest positive mechanism result of the continuation, but remains an
oracle because the teacher delta is unavailable at inference.

## Stage 5U--5V: first distillation and fixed feather

The unchanged 5,777-parameter Stage-5D head was trained on six right-tick288
pairs and evaluated on right tick318.

Stage 5U reduced Train delta MSE 96.90% and evaluation delta MSE
79.52--88.30%. ROI improved 35.78--82.04%, and object remnants were visibly
suppressed. However no scene passed every gate because boundary improvement
ranged from -22.07% to +16.92%. No checkpoint was accepted.

Teacher delta energy analysis showed core mean magnitude about 0.22--0.42,
versus only 0.008--0.049 in surrounding rings. Stage 5V therefore tested the
existing fixed two-ring State Spine feather. It was `NO_GO`: the feather
removed boundary influence but also removed genuine wall completion signal;
t03 ROI gain fell to 72.27--77.09% and boundary gain to 34.67--37.49%.

## Stage 5W: tenfold data expansion

Without new Minecraft capture, existing Train pairs were expanded to:

- six scenes;
- left and right directions;
- train ticks 288/294/300/306/312: 60 pairs;
- excluded intra-scene evaluation tick318: 12 pairs.

Result: `PASS_V8_STAGE5W_EXPANDED_ALIGNED_TEACHERS`, 72/72.

- mean teacher/Sparse outside MAE: 0.6841 (maximum 1.2716);
- mean local-oracle ROI improvement: 98.21%;
- mean local-oracle boundary improvement: 90.39%;
- mean outside change: 0.1547;
- maximum clipped fraction: 0.3906%.

One pre-result code error was caught: the old seed mapper only enumerated
ticks 288/318. It was replaced with a deterministic ordering over all even
ticks 288--318. No output had been saved before the correction.

## Stage 5X: unchanged-head expanded-data test

The exact Stage-5U head and budget were retained. Only training examples
changed from six to sixty.

Result: `NO_GO_V8_STAGE5X_EXPANDED_TEACHER_DISTILLATION`.

- Train delta MSE reduction: 89.28%;
- evaluation mean delta MSE reduction: 82.49%;
- evaluation mean ROI improvement: 57.47%;
- evaluation mean boundary improvement: only 0.12%;
- mean outside effect: 0.151;
- t03 left/right ROI gain: 26.16% / 19.12%;
- t03 left/right boundary gain: -23.63% / -36.82%.

No evaluation pair passed all locked gates and no checkpoint was saved. The
visuals still show useful core deletion in many views, but the result cannot be
accepted as boundary-faithful teacher distillation.

A second pre-training input parsing error was caught because tick was encoded
only in `pair_id`, not a manifest field. It was corrected before optimization;
no partial training result existed.

## Current conclusion

The work separates the earlier failure into two parts:

1. **Supervision/oracle problem: resolved within Train scope.** Same-noise
   destroyed-prompt OASIS teachers are aligned, style-compatible, and locally
   transportable across 72/72 pairs.
2. **Learned counterfactual prediction: unresolved.** A shallow 5 x 5 effective
   receptive-field head learns the high-energy deletion core but cannot infer
   hidden stripe phase and near-zero boundary residual reliably. Tenfold more
   samples do not fix this.

OASIS, VAE and the existing v7 Coupler remained frozen; zero gate/support
neutrality held; combined learned parameters were 243,155 (<1M); Dev and Test
were never accessed.

No Stage-5U or Stage-5X checkpoint is accepted. The latest accepted model
baseline remains unchanged.

## Next controlled experiment

If work continues, hold Stage-5W data, aligned targets, direct delta loss,
384-update budget and tick318 evaluation fixed. Change exactly one architecture
variable: replace the 5,777-parameter 5 x 5-effective-receptive-field head with
a still-submillion multi-scale/dilated local head that can observe enough wall
context to infer material phase while learning a near-zero boundary output.

Do not collect more of the same fixed-scene timepoints or add more hand-tuned
loss terms before that architecture test.

## Primary artifacts

- `outputs/visual_coupler_v8_stage5p_5x_summary.json`
- `outputs/visual_coupler_v8_stage5s_aligned_oasis_teacher_audit/`
- `outputs/visual_coupler_v8_stage5t_local_teacher_transport_audit/`
- `outputs/visual_coupler_v8_stage5w_expanded_aligned_teachers/`
- `outputs/visual_coupler_v8_stage5x_expanded_teacher_distillation/`
