# H9-B result — Train-only placement capture

Status: `PASS_H9B_TRAIN_CAPTURE`
Scope: six Train-only real-engine episodes. OASIS/VAE were not called and no training occurred.

## Result

All six P4 Train/right geometries passed the H9-A-valid lifecycle. The pool covers dirt twice, oak log twice, and stone twice. Every episode recorded:

```text
tick 160: block_destroyed
tick 170: block_placed
State Spine final: present=true, inventory=0, version=2
sidecars: v000 intact, v001 destroyed, v002 re-placed
```

The physical placement uses the declared H9 support anchor and a true centre-ray click. The State Spine inventory remains event-derived rather than copied from creative-mode inventory.

## Data produced

| Item | Count |
|---|---:|
| Train scenes / valid episodes | 6 / 6 |
| Target materials | 3 |
| Versioned scene-voxel sidecars | 18 |
| Lifecycle transitions | 12 |
| OASIS/VAE calls | 0 |
| Training runs | 0 |

## Interpretation

This is a clean input pool for a later placement-state visual experiment, not a successful placement-generation result. The next scientific decision is whether the existing frozen Visual Coupler can obtain any held-out visual signal from `v000/v001/v002` without destabilizing the prior destroyed-state result. That must be a separate fixed-budget, Train-only experiment with its own Dev gate.

## Artifacts

- Machine-readable report: `outputs/state_spine_h9b_placement_train/report.json`
- Capture plan: `outputs/state_spine_h9b_placement_train/plan.json`
- Engine contact sheet: `outputs/state_spine_h9b_placement_train/h9b_engine_contact.png`
