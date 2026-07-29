# Visual Coupler v8 Stage 8B recursive predicted-residual lock

## Question

Stage 8A proved that State Spine projection aligns a **previous oracle residual**
to the current destroyed-state correction. Stage 8B removes that oracle runtime
input and asks:

> When history is the model's own previous predicted residual, does State Spine
> projection-aligned recursive transport outperform leaving that prediction at
> its old image coordinates?

## Data split

- accepted Stage 7A2 Train-only sequence-shared-seed cache;
- 12 sequences: six Train scenes × left/right;
- train targets: ticks 268, 270 and 272;
- held temporal evaluation: tick274 only;
- tick274 target is never used for optimization or checkpoint choice;
- no Dev/Test access, Minecraft recapture or hyperparameter search.

## Equal-capacity conditions

Train two 13,329-parameter heads from an exactly copied initialization with the
same data, optimizer, update count and seed:

1. **raw predicted-residual control**: the previous prediction remains at its
   previous image coordinates and is intersected with current support;
2. **State Spine aligned predicted residual**: the previous prediction is
   transported from the previous projected target-voxel box to the current box
   using the Stage 8A affine grid and current support.

At tick268 both histories are exactly zero. At every later tick history is the
same model's own previous prediction, detached before reuse. No previous/current
teacher delta, target RGB, future frame, reference bank or optical flow enters
the runtime input.

## Architecture and optimization

The head is unchanged from Stage 7B:

```text
16 current Sparse latent
+ 1 current support
+ 8 current State Spine blueprint channels
+ 16 previous predicted-residual channels
-> width 32, dilations 1/2/4
-> bounded local 16-channel correction
```

- Adam, learning rate 0.02, no weight decay;
- 384 full-sequence updates;
- equal weight for ticks 268/270/272;
- previous prediction detached between ticks (no BPTT);
- seed `2026072913`;
- OASIS, VAE and v7 frozen; v7 gate zero;
- total v7 + candidate parameters: 250,707, below one million.

## Held-tick candidate gates

The aligned model must satisfy:

- at least 10/12 tick274 examples pass the existing complete learned-head gate;
- all four wall examples pass;
- Train delta-MSE reduction >= 70%;
- zero gate/support/geometry neutrality, exact locality, bounded output and all
  freeze/seal checks.

The existing complete gate requires delta-MSE reduction >=30%, RGB ROI gain
>=40%, RGB boundary gain >=20%, >=40% retained oracle ROI/boundary gain,
outside worsening <=1, destroyed closer than intact and finite/local output.

## Attribution gates

Relative to the equal-capacity raw transport control on held tick274:

- all-pair boundary-improvement advantage >=5 percentage points;
- wall boundary-improvement advantage >=5 percentage points;
- all-pair ROI-improvement advantage no worse than -2 percentage points;
- aligned wins boundary and delta MSE on at least 8/12 examples each;
- tick272→274 RGB change-matching error improves >=10% macro;
- at least 8/12 transitions improve;
- all four wall transitions improve.

## Integrity

- raw and aligned heads have identical parameter count and initial state dict;
- history at tick268 is exactly zero and later history is non-zero after
  training;
- projection uses only State Spine camera/object geometry;
- zero gate/support/geometry remain bitwise neutral;
- OASIS/VAE/v7 frozen, no Dev/Test access.

## Decision

- **PASS:** save only the aligned checkpoint. Next evaluate it in a Train-only
  continuous rollout before any Dev access.
- **NO_GO:** save no checkpoint and stop the current temporal-head family. Do
  not tune width, kernel, loss or threshold; move to actual continuous rollout
  collection or a different object-coordinate memory representation.

## Claim boundary

Even PASS is short recursive predicted-residual transport in six fixed Train
scenes with one held camera tick. It is not unseen-scene persistence, free-run
OASIS memory, general 3D memory or final closed-loop evidence.
