# Open OASIS: State Spine–Visual Coupler

A compact, reproducible research prototype that connects deterministic
interaction state to a **frozen OASIS** visual world.

The release demonstrates one deliberately narrow loop: in a fixed Minecraft
scene, one target block remains present after an off-screen revisit, is
destroyed only by a valid centered attack, increments inventory exactly once,
and remains absent after a second revisit.

![Fixed-f02 closed-loop stages](reproduction/fixed_f02/evidence/large_angle_closed_loop_contact.png)

[Watch the canonical demo](reproduction/fixed_f02/evidence/demo_large_angle_closed_loop.mp4)
· [Inspect the system diagram](reproduction/fixed_f02/evidence/system_overview.png)
· [Read the complete result boundary](docs/RESULTS_AND_LIMITATIONS.md)

## What this release contains

| Component | Responsibility | Parameters |
|---|---|---:|
| State Spine | Ray hit, object state, tool validity, inventory, version | 0 |
| Visual Coupler V5 | Local state-conditioned OASIS token update | 160,593 |
| Reference corrector + adaptive scope | Fixed-scene latent-reference cleanup | 658 |
| OASIS + VAE | Frozen visual generation stack | 837,189,952 |

The final result also uses version-matched local latent transport. Traditional
rendering is limited to the hand, tool, crosshair, and inventory UI; it never
draws the target block or feeds pixels back into OASIS.

## Reported fixed-scene result

- Three seeds: `2026071502`, `2026071503`, `2026071504`
- Intact-object detection: **100%**
- Destroyed-state detected resurrection: **0%**
- State/inventory correctness: **3/3 rollouts**
- Added learned parameters: **161,251 (0.0193%)**

These are reference-conditioned diagnostics for the same fixed `f02` scene.
They do **not** establish cross-scene generalization, general 3D memory, or that
the Visual Coupler alone learned persistence.

## Quick start

Python 3.12 was used for the reported Apple Silicon/MPS run.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
python scripts/run_demo.py --check-only
python scripts/run_tests.py
```

The integrity check and contract tests do not require the multi-gigabyte base
weights. To regenerate OASIS frames:

```bash
python scripts/download_weights.py
python scripts/run_demo.py --config configs/fixed_f02.yaml
```

Full multiseed and ablation runs are available through:

```bash
python scripts/evaluate_multiseed.py
python scripts/evaluate_ablation.py
```

## Repository map

```text
configs/          Canonical fixed-f02 configuration
docs/             Method, reproducibility, data, results, and limitations
reproduction/     Small checkpoints, fixed-f02 inputs, reports, and demo
scripts/          User-facing commands
tests/            Lightweight contracts and tiny fixtures
src/open_oasis/   Installable source package
  oasis/          Frozen OASIS model and inference
  state_spine/    Deterministic interaction state
  visual_coupler/ Lightweight state-to-visual coupling
  presentation/   HUD and video utilities
  evaluation/     Closed-loop, multiseed, and attribution evaluation
  training/       Two retained auxiliary training components
```

The complete experiment history is preserved separately on the
[`archive/full-experiment-history`](https://github.com/JANZeee/open-oasis/tree/archive/full-experiment-history)
branch. The default branch intentionally exposes only the reproducible
fixed-f02 release.

## Documentation

- [Method](docs/METHOD.md)
- [Reproducibility](docs/REPRODUCIBILITY.md)
- [Results and limitations](docs/RESULTS_AND_LIMITATIONS.md)
- [Data, weights, and licensing](docs/DATA_AND_LICENSE.md)

This repository retains historical Python class and checkpoint names where
renaming would break compatibility. In current terminology, WorldBridge is the
**State Spine**, and the spatial/state adapter is the **Visual Coupler**.
