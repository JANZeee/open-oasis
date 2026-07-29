# 2026-07-28 — Stage 3C v7 dynamic temporal cache and main training

## Outcome

Stage 3C completed the locked Train-only optimization:

- `PASS_V7_TEMPORAL_CACHE`;
- `PASS_V7_MAIN_TRAIN`;
- four unselected candidate checkpoints at updates 96, 192, 288 and 384.

This is a successful candidate-generation stage. It is not checkpoint
selection, Dev transfer evidence, sealed-Test evidence or proof of improved
closed-loop video quality.

## Data decision

The six accepted Train scenes already contained a clean moving return window,
so Minecraft did not need to be relaunched and the collection scripts did not
need to be changed.

The original endpoint cache used ticks 288–318, after the camera had stopped.
Its nominal adjacent frames were exact static duplicates, which made the smoke
run's temporal loss zero. A read-only audit identified ticks
268/270/272/274 as the conservative dynamic window:

- six Train scenes and two turn directions;
- intact and destroyed counterfactual states;
- 96 records and 24 state-specific four-frame groups;
- adjacent full-frame RGB MAE 4.7321–13.2795, mean 7.8604;
- adjacent latent absolute delta 0.2233–0.3657, mean 0.2888;
- dominant difference component share at least 94.82%;
- mask fraction 1.29%–6.24%;
- minimum viewport margin 79 px.

The scripted camera rotations are represented by camera pose, but
`derived_action_25d` is zero because the recorder applies the scripted camera
pose before constructing the input snapshot. The resulting objective must
therefore be described as **teacher-forced pose-conditioned adjacent-view
consistency**, not action-conditioned rollout learning.

## Minimal temporal correction

The correction was locked before the main run in:

- `research/VISUAL_COUPLER_V7_TEMPORAL_AMENDMENT_2026-07-28.md`.

For each adjacent pair, the two views now use their own image prompt and
frozen-OASIS context. They use the same deterministic noise seed but each runs
its own DDIM10 trajectory. At `t=99`, the student side retains gradients and
the adjacent teacher side is detached. The loss is evaluated over the union
of the two projected local supports. Its weight of 0.25 is applied once per
optimizer update rather than being inadvertently divided by the two endpoint
replay timesteps.

Only the necessary files were added:

- `build_visual_coupler_v7_temporal_cache.py`;
- `train_visual_coupler_v7_main.py`;
- the temporal amendment above.

No collector, validation framework or sealed split was expanded.

## Main-run configuration

- seed: `2026072501`;
- fresh Visual Coupler v7 initialization;
- parameters: **237,378** (<1,000,000);
- frozen OASIS and VAE;
- 384 optimizer updates;
- AdamW, learning rate `5e-5`, weight decay 0;
- endpoint supervision at `t=299` and `t=99`;
- temporal supervision at `t=99`;
- endpoint schedule: two independently seeded permutations of 192 Train
  pairs;
- temporal schedule: balanced seeded cycling over 144 ordered adjacent units;
- loss weights: ROI 1.0, boundary 0.5, outside 0.1, state rank 0.25,
  temporal 0.25;
- checkpoints saved without Train-based selection at updates
  96/192/288/384.

The run took 3,372.45 s (56.21 min) on MPS. Current allocated memory changed
from 3.402 GB to 3.408 GB, while driver allocation remained 5.013 GB. There
was no progressive memory growth.

## Optimization diagnostics

| updates | weighted loss mean | ROI mean | temporal mean | gradient norm mean | gradient norm max | gate at end |
|---|---:|---:|---:|---:|---:|---:|
| 1–96 | 0.476476 | 0.275843 | 0.455758 | 0.002504 | 0.007282 | 0.203785 |
| 97–192 | 0.472341 | 0.277140 | 0.433408 | 0.018294 | 0.135073 | 0.211643 |
| 193–288 | 0.444169 | 0.253238 | 0.427733 | 0.072253 | 0.175296 | 0.218651 |
| 289–384 | 0.419872 | 0.241120 | 0.371894 | 0.069479 | 0.348553 | 0.221027 |

All 384 losses and gradients were finite and positive. No update reached the
gradient-clipping threshold. The temporal state counts were
190 intact/194 destroyed and the direction counts were 195 forward/189
reverse. This is balanced coverage, not a claim of strict alternation.

Comparing the first and fourth 96-update blocks, ROI mean fell by 12.59%,
temporal mean by 18.40% and weighted total by 11.88%. Boundary mean rose from
0.003056 to 0.004385 (+43.49%) and outside mean rose from 0.002596 to
0.002716 (+4.61%). Their absolute values remain small, but the direction of
change makes boundary/outside Dev gates necessary; Train ROI improvement alone
must not select a checkpoint.

A nonzero temporal loss proves that the corrected data and backward path
carry a changing-view signal. It does not by itself prove improved temporal
video stability.

## Train-only RGB diagnostic

The final update was compared with the fresh initialization on four fixed
Train endpoint probes:

| subset | before ROI RGB MAE | after ROI RGB MAE | change |
|---|---:|---:|---:|
| all four probes | 15.3502 | 14.5035 | −5.52% |
| destroyed only | 14.0022 | 13.6970 | −2.18% |
| intact only | 16.6982 | 15.3100 | −8.31% |

Lower is better. Manual inspection of the contact sheet shows modest local
changes consistent with these small numerical gains, not a qualitative
breakthrough. The destroyed-background improvement is especially limited.
Visible destroyed-state residuals are not eliminated.
These probes use Train scenes `v7_t00` and `v7_t03` at static tick 288 and
have no checkpoint-selection role.

Primary visualization:

- `outputs/visual_coupler_v7_main_train/train_only_rgb_before_after.png`.

## Integrity checks

The machine audit passed:

- 384 consecutive curve rows;
- every one of the 192 endpoint pairs appears exactly twice;
- only `v7_t00`–`v7_t05` Train records are indexed;
- no Dev or Test path is indexed;
- OASIS and VAE remain frozen;
- all four checkpoint files match the SHA-256 values in the report and load
  strictly into a fresh 237,378-parameter v7 module;
- initial and final zero-gate/zero-mask latent and RGB outputs are bitwise
  neutral;
- State Spine, local reference projection and spatial-adapter core tests pass;
- relevant Python modules compile and `git diff --check` passes.

Candidate hashes:

| update | checkpoint SHA-256 |
|---:|---|
| 96 | `fb304acaf47c8048898cb5def133bc8758db7409a1f466af0e0384d978e3c105` |
| 192 | `086b36a83ce32de53230453365bebfc642566d99163491d9871687109f699728` |
| 288 | `44b32885e3f2363ed230f6342af277bbba4e7335ba7a2e97713527948ab7bac4` |
| 384 | `2ad3163a7fcd7a7ceedea7e841149cec529c1c835a99e6a1b43705042a2db141` |

Primary machine-readable artifacts:

- `outputs/visual_coupler_v7_temporal_cache/report.json`;
- `outputs/visual_coupler_v7_main_train/report.json`;
- `outputs/visual_coupler_v7_main_train/curve.jsonl`;
- `outputs/visual_coupler_v7_main_train/checkpoints/`.

## Decision and next gate

**PASS for Train-only candidate generation.**

The locked Dev scenes have not yet been captured. The next valid experiment is
therefore to collect and structurally validate `v7_d00`–`v7_d02`, then evaluate
all four fixed candidates against the locked baseline using one unchanged
evaluator and no optimizer updates. Dev may select one checkpoint and one
stopping point. Test must remain sealed until the checkpoint, evaluator,
thresholds and failure rules are locked.

If none of the four candidates improves destroyed-state Dev quality without
unacceptable outside-mask or temporal degradation, stop model tuning and
report `NO_GO_V7_DEV`; do not select update 384 merely because it is the final
checkpoint.
