# Open OASIS: State Spine–Visual Coupler

[![English](https://img.shields.io/badge/Language-English-2563EB)](README.md)
[![简体中文](https://img.shields.io/badge/语言-简体中文-D1D5DB)](README.zh-CN.md)

> In an unreal generated world, I try to hold on to a trace of certainty.

A research prototype built entirely on consumer local hardware. A deterministic
**State Spine** maintains authoritative interaction facts, while a lightweight
**Visual Coupler**, local latent transport, and a frozen **OASIS** connect those
facts to the generated visual world.

[Watch the demo](reproduction/fixed_f02/evidence/demo_large_angle_closed_loop.mp4)
· [Reproduce the result](#reproduction)
· [Read the result boundary](docs/RESULTS_AND_LIMITATIONS.md)

![Fixed-f02 closed-loop stages](reproduction/fixed_f02/evidence/large_angle_closed_loop_contact.png)

## Why I built this

Generative world models are attracting growing attention from the game
industry. Yet in interactive settings involving long rollouts and
action-conditioned generation, current methods can still suffer from visual
drift, inconsistent state, and mismatches between interaction logic and visual
feedback. These failures hurt the play experience. More fundamentally, if a
model only generates visual content without closing the
action–state–feedback loop, it simply is not much fun to play.

I have not studied world models for very long. Although the concept was
proposed much earlier, playable generative worlds have only begun to receive
broad interest in recent years. When I first saw a generative-world demo that
did not yet support interaction, I wondered whether traditional game logic
could be combined with a generative model. Players might then keep the
dynamism and novelty of a generated world while retaining the stable,
controllable rules, state management, and interaction feedback of a
traditional game system.

My idea was to introduce a conventional state system that gives a generative
world explicit state constraints and rule validation. It would keep object
existence, interaction preconditions, event order, and causal outcomes
consistent. A bridging layer could then connect this structured state to the
generation process and give an otherwise visually driven world a more reliable
form of interaction.

This bridge is not intended to replace the generative model. I think of it more
like a cybernetic augmentation: it preserves the openness and novelty of the
generated world while adding verifiable rules, memory, and feedback. Like
Sandevistan and Kerenzikov in *Cyberpunk 2077*, it does not rebuild the entire
body; it extends the limits of action and response on top of what is already
there.

The idea felt like a small flash of inspiration. Similar directions already
exist elsewhere, but I still wanted to try it myself and answer three
questions:

1. Can this idea actually work?
2. Can today's AI understand the idea and help me build it?
3. Since most generative-model research demands large datasets and substantial
   compute, can a hybrid approach reduce that dependence?

I therefore limited the entire project—data collection, training, and
inference—to my **16 GB MacBook Pro M2 Pro**, which I bought with the first
month's salary from my first internship. It sounds like an attempt to move a
great weight with very little force, perhaps even an absurd one. But that is
also the experimental setting of this project.

## The idea

The **State Spine** is the sole authoritative source of truth. It maintains
camera state, center-ray hits, object identity and presence, damage progress,
tools, events, inventory, and state versions. The generative world model
continues to synthesize frames from player actions and visual context.

The **Visual Coupler** maps structured State Spine information to local
conditions on OASIS tokens. The complete system also uses version-matched local
latent transport to project a visual memory of the intact object or destroyed
background into the current view. OASIS and the VAE remain frozen; the
837M-parameter visual backbone is never retrained.

The hand, tool, crosshair, and bottom inventory bar are drawn by a stable
traditional presentation layer. They are composited only at the end: they
never feed back into OASIS, never modify the world latent, and never draw or
cover the target block. The target's persistence, destruction, disappearance,
and revisit state still come from the OASIS visual path.

![State Spine–Visual Coupler architecture](reproduction/fixed_f02/evidence/system_overview.png)

## The minimal closed loop

Rather than attempting to build a complete Minecraft system, I evaluated one
fixed scene, one target block, one correct tool, and one inventory slot through
an 83-frame trajectory:

```text
observe an intact block
→ turn until the block leaves the view
→ return and verify that it is still present
→ hit it at the crosshair with the correct tool
→ let State Spine mark it destroyed and increment inventory exactly once
→ turn away again
→ return and verify that the block does not resurrect
```

If the center ray misses, the tool is wrong, or no attack occurs, State Spine
does not permit a destruction event. The result is therefore not merely a
patch of pixels being erased. An authoritative state first decides what should
happen, and the visual path then tries to produce a frame consistent with that
fact.

### Demo and controls

- [Final closed-loop demo](reproduction/fixed_f02/evidence/demo_large_angle_closed_loop.mp4)
- [OASIS without this project's modules](reproduction/fixed_f02/evidence/official_oasis_full_window.mp4)
- [Complete stage sheet](reproduction/fixed_f02/evidence/large_angle_closed_loop_contact.png)
- [Machine-readable three-seed results](reproduction/fixed_f02/evidence/multiseed_report.json)
- [Component attribution and ablations](reproduction/fixed_f02/evidence/attribution_report.json)

## System scale

| Component | Responsibility | Parameters | Status |
|---|---|---:|---|
| State Spine | Hit logic, object state, tool, inventory, version | 0 | Deterministic |
| Visual Coupler V5 | Local state-conditioned OASIS token update | 160,593 | Frozen after training |
| Reference corrector + adaptive scope | Fixed-scene local-reference correction | 658 | Frozen after training |
| **All added learned parameters** | Lightweight visual interface | **161,251** | **0.0193% of backbone** |
| OASIS + VAE | Visual generation backbone | 837,189,952 | Always frozen |

A small parameter count does not mean that the Visual Coupler solved visual
consistency by itself. The ablations show that version-matched local latent
transport is also critical. The most accurate description of this work is a
**fixed-scene hybrid system combining authoritative state, local visual
memory, a lightweight learned interface, and a frozen generator**.

## Inference optimization

Interactive world models must continuously generate frames from player
actions, so inference latency directly affects the play experience. I reuse
context computations that do not change across the current DDIM denoising
steps, and combine a rolling context window with a temporal-attention KV cache
to avoid repeatedly forwarding the entire window.

The reported configuration uses an eight-frame context, ten DDIM steps, and an
exact window. The canonical Apple Silicon/MPS run records a mean OASIS time of
approximately **1.68 seconds per frame**. This is a measurement of this local
research implementation, not an official OASIS deployment benchmark, and it is
still far from real-time game frame rates.

## Results

Three diffusion seeds in the fixed `f02` scene—
`2026071502 / 2026071503 / 2026071504`—produced:

| Metric | Result |
|---|---:|
| Target detection in visible intact frames | **100%** |
| Detected resurrection in destroyed state | **0%** |
| Intact / destroyed A/B state classification | **100% / 100%** |
| Correct destruction, inventory, and state version | **3 / 3 rollouts** |
| Relative intact-path ROI MAE reduction | **49.57%** |
| Relative destroyed-path ROI MAE reduction | **28.69%** |
| Mean State Spine step time | **0.032 ms** (canonical seed) |

Within this controlled experiment, the system maintained the logical object
state through two leave-and-return sequences. After destruction, inventory was
updated correctly and no target resurrection was detected on the second
revisit. The result suggests that combining an authoritative game-state system
with a generative world is a viable direction: the generator provides an open,
dynamic visual world, while the state system supplies a stable and verifiable
basis for interaction.

## Limitations

This result covers **one fixed scene, object, material, tool, inventory slot,
and bounded camera trajectory**. The three seeds test diffusion sampling
randomness only; they do not test new scenes or geometry. The system does not
demonstrate general 3D memory, and the Visual Coupler alone did not learn
general object persistence.

The evaluation is reference-conditioned. The injected latent references and
RGB scoring targets are different tensors, but they derive from the same
paired `f02` intact/destroyed images. The current ROI MAE and A/B metrics
therefore describe fidelity within this controlled task, not independent
visual generalization.

State Spine can guarantee the logical result, but it cannot eliminate all
visual instability in the generator. During large camera changes and
destroyed-state revisits, intermediate frames can still contain texture drift,
deformation, translucent edges, background-completion artifacts, or temporary
block-like structures. This is an **engineered, object-centric local
visual-memory prototype**, not a learned universal world-consistency solution.

The next meaningful challenges are independent visual evaluation, smoother
learned de-occlusion and reprojection, and extension to new scenes, objects,
and interactions.

## A final note

Thank you to everyone who listened to the idea, discussed it with me, and
offered help. And thank you to AI for making it possible for an ordinary kid's
wild idea to become a running, testable prototype.

I happened to become interested in this path and built only a very small
system. Still, I believe that if generative world models and traditional game
systems truly mature together, they may create a fascinating kind of game
experience. If a virtual world like the OASIS in *Ready Player One* ever becomes
real, I know I will be one of its devoted players.

## Reproduction

The reported run uses Python 3.12 and Apple Silicon/MPS. Multi-gigabyte base
weights are not included in this repository.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"

# These checks do not require the OASIS base weights
python scripts/run_demo.py --check-only
python scripts/run_tests.py

# Download official base weights and run the canonical demo
python scripts/download_weights.py
python scripts/run_demo.py --config configs/fixed_f02.yaml
```

Three-seed aggregation and component ablations:

```bash
python scripts/evaluate_multiseed.py
python scripts/evaluate_ablation.py
```

## Repository map

```text
configs/          Canonical fixed-f02 configuration
docs/             Method, reproducibility, data, results, and limitations
reproduction/     Checkpoints, fixed-f02 inputs, reports, and demo
scripts/          User-facing commands
tests/            Lightweight contracts and tiny fixtures
src/open_oasis/   Installable source package
  oasis/          Frozen OASIS model and inference
  state_spine/    Deterministic interaction state
  visual_coupler/ Lightweight state-to-visual coupling
  presentation/   HUD and video utilities
  evaluation/     Closed-loop, multiseed, and attribution evaluation
  training/       Retained auxiliary training components
```

The complete experiment history is preserved on the
[`archive/full-experiment-history`](https://github.com/JANZeee/open-oasis/tree/archive/full-experiment-history)
branch. The default branch intentionally retains only the reproducible
fixed-f02 release.

## Documentation

- [Method](docs/METHOD.md)
- [Reproducibility](docs/REPRODUCIBILITY.md)
- [Results and limitations](docs/RESULTS_AND_LIMITATIONS.md)
- [Data, weights, and licensing](docs/DATA_AND_LICENSE.md)

Some historical Python class names remain unchanged for checkpoint
compatibility. In the current terminology, WorldBridge is the **State Spine**,
and the Spatial/State Adapter is the **Visual Coupler**.
