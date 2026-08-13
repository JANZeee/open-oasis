# StateSpine-OASIS

**State-authoritative interaction for a frozen generative world model.**

<a href="./README.md"><kbd><strong>English</strong></kbd></a>
<a href="./README.zh-CN.md"><kbd>简体中文</kbd></a>

> In an unreal generated world, I try to hold on to a trace of certainty.

A research prototype built entirely on consumer local hardware. A deterministic
**State Spine** maintains authoritative interaction facts, while a lightweight
**Visual Coupler**, local latent transport, and a frozen **OASIS** connect those
facts to the generated visual world.

[Watch the demo](reproduction/fixed_f02/evidence/demo_large_angle_closed_loop.mp4)
· [Reproduce the result](#reproduction)
· [Read the result boundary](docs/RESULTS_AND_LIMITATIONS.md)
· [July 2026 research update](reproduction/research_2026_07/README.md)
· [August 2026 research update](#august-2026-research-update)

![Fixed-f02 closed-loop stages](reproduction/fixed_f02/evidence/large_angle_closed_loop_contact.png)

## August 2026 research update

**Updated: 2026-08-13.** The compact fixed-f02 release above is unchanged.
The latest research branch extends the interaction contract from destruction
to a grounded **destroy → place** loop and tests whether a new
reference-conditioned Visual Coupler can repair local generation boundaries.

| Update | Result | Evidence boundary |
|---|---:|---|
| State Spine V2 grounded interaction | Lifecycle `0 → 1 → 2`; inventory `0 → 1 → 0`; six grounded Train scenes passed | Deterministic real-Minecraft capture/replay |
| H16 State Spine contract benchmark | Valid break/place plus ray-miss, wrong-tool, no-attack, invalid-place, and empty-inventory controls over dirt/oak log/stone | **48/48** pre-registered real-Minecraft trials passed |
| H12 version-matched visual routing | Destroyed ROI MAE **−11.24%**; placed ROI MAE **−31.84%** | Useful fixed-scene signal, but strict locality did not pass |
| H13 two-stream DDIM locality | Latent cells outside the allowed support were restored to the paired frozen-OASIS branch | Partial result; placed boundary gate missed |
| H15 boundary-residual Visual Coupler | **238,914** trainable parameters; placed inner-boundary MAE **−0.71%** versus a preregistered **−5%** target | **NO-GO**; safe and local, but not visibly effective |

### New break–place presentation

![Destroy, inventory increment, turn, place, inventory decrement, and second turn](reproduction/research_2026_08/evidence/break_place_hud_contact.png)

**[▶ Watch the 6.7-second break–place demo](reproduction/research_2026_08/evidence/break_place_hud_demo.mp4)**

The presentation shows
`target present → destroy → inventory +1 → small turn → place → inventory -1 → small turn`.
The world layer is frozen OASIS under version-matched local reference
conditioning. HUD, hand, tool, crosshair, and exact inventory count are a
presentation-only layer; no traditional proxy block is used. This is a
fixed-scene endpoint presentation, not a natural continuous rollout, and it
does not use H15 as a successful visual model.

### Latest learned-module result

![H15 independent-Dev quantitative summary](reproduction/research_2026_08/evidence/h15_boundary_result_summary.svg)

H15 preserved locality and did not introduce global drift, but its learned
boundary correction remained too small to support a visual-success claim. The
full code, protocols, positive results, and retained negative ablations are on
the [`release/state-spine-visual-coupler`](https://github.com/JANZeee/statespine-oasis/tree/release/state-spine-visual-coupler)
research branch.

### August 13 conclusion

The newly expanded evidence supports a deliberately narrow conclusion:
**State Spine deterministically enforces real Minecraft ray/tool-gated
destroy–place–inventory transitions in controlled single-target scenes.** The
visual route remains fixed-scene and reference-conditioned. H12/H13/H15 do not
establish a general learned Visual Coupler, continuous rollout consistency,
off-screen memory, or cross-scene visual generalization.

- [H16 48-trial contract report](https://github.com/JANZeee/statespine-oasis/blob/release/state-spine-visual-coupler/research/STATE_SPINE_H16_REAL_MINECRAFT_CONTRACT_RESULT_2026-08-13.md)
- [Unified H12/H13/H15 evidence register](https://github.com/JANZeee/statespine-oasis/blob/release/state-spine-visual-coupler/research/STATE_SPINE_VISUAL_EVIDENCE_REGISTER_2026-08-13.md)
- [Current scope and convergence plan](https://github.com/JANZeee/statespine-oasis/blob/release/state-spine-visual-coupler/research/STATE_SPINE_PROJECT_STATUS_AND_CONVERGENCE_PLAN_2026-08-13.md)

## Why I built this

Generative world models are attracting growing attention from the game
industry. Yet in interactive settings involving long rollouts and
action-conditioned generation, current methods can still suffer from visual
drift, inconsistent state, and mismatches between interaction logic and visual
feedback. These problems affect the experience of playing. On the other hand,
if a model only generates visual content and lacks an
action–state–feedback loop, then it is simply not fun.

I actually have not known much about world models, nor have I known them for
very long. Although the concept was proposed early, it has only truly landed
and attracted people's interest in the past two years. Quite a while ago, when
I first saw a generative-world-model demo, that demo did not yet have
interactive ability. I was already thinking about combining a traditional game
engine and its logic with a generative model. It could let players experience
the dynamism and freshness of a generated world, while also using the
certainty of a traditional game engine in rules, state management, and
interaction feedback to preserve a stable and controllable game experience.

I thought: could I introduce a traditional state machine to provide explicit
state constraints and rule validation for a generative world model, keeping
object existence, interaction conditions, event order, and causal relations
consistent? Then could a “bridging layer” connect those structured states to
the model's generation process, giving a world model that originally lacked
interaction a new way to interact? This bridge would not replace the
generative model. It would be more like a cybernetic augmentation: preserving
the openness and freshness of the generated world, while adding verifiable
rules, memory, and feedback. Like “Sandevistan” and “Kerenzikov” in
*Cyberpunk 2077*, they do not reshape all of a person's abilities; they extend
the boundaries of action and reaction on top of the existing body.

Interestingly, this idea was my own “flash of inspiration.” Although similar
work already exists in other respects, I still wanted to try it. First, I
wanted to give myself an answer: can this idea really be realized? Second:
today's AI is so powerful—can it understand and help my idea? Third: a lot of
generative-model research requires huge amounts of data and compute. Could my
idea reduce that dependence? So I limited all the research content and the
entire process, including data collection, training, and inference, to the
**16 GB MacBook Pro M2 Pro** I bought with the first month's salary from my
internship. It sounds like “trying to move a thousand pounds with four
ounces.” Absurd, isn't it?

## The idea

In this project, the traditional state machine maintains verifiable
information such as object states, interaction prerequisites, event outcomes,
and inventory. The generative world model generates subsequent frames from
player actions and the current visual context. The bridging layer maps
structured state from the state machine into conditions on the generation
process, so that object appearance, disappearance, interaction outcomes, and
later revisits can remain consistent with the logical state.

To test this idea, I use a fixed-scene
“observe–leave the view–return–destroy–return again” task, asking whether the
system can maintain visual continuity, interaction-logic consistency, and
traceable state at the same time.

I built a **State Spine** to maintain object presence, interaction events, and
inventory changes in the world. I also designed a **Visual Coupler** to inject
this state information into the inference process of the generative world
model. In this way, the model can not only generate continuous game frames,
but can also show the corresponding visual result after player interaction:
an object being retained, destroyed, or revisited.

Object consistency is another key problem for interactive generative world
models. When a player leaves an object's view and later returns, the model must
not only generate quickly; it should also keep the object's position,
appearance, and interaction outcome consistent with its prior state. I record
the object state through State Spine and use the bridge to feed that
information back into generation, so the object can be shown more consistently
from later views. After the object has been destroyed, the system should also
prevent it from appearing again by mistake.

In the current implementation, State Spine is the sole authoritative source of
truth for the camera, center-ray hit, object identity and presence, damage,
tool, events, inventory, and state version. The complete visual path combines
Visual Coupler with version-matched local latent transport. OASIS and the VAE
remain frozen. The hand, tool, crosshair, and inventory are composited only at
presentation time and never draw or cover the target block.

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

**Complete HUD closed loop**

![Fixed-scene closed-loop demo with the complete HUD](reproduction/fixed_f02/evidence/closed_loop_hud.gif)

The target is observed, leaves the field of view, returns intact, is destroyed
after the State Spine accepts the attack, and remains absent on the second
return. The hand, tool, crosshair, and inventory HUD are traditional
presentation overlays; the target block and destroyed background are generated
by frozen OASIS with the Visual Coupler and local visual memory.

**Five-way component attribution**

![Five-way component attribution](reproduction/fixed_f02/evidence/attribution_5way.gif)

`A` = Coupler only, `B` = full system without the reference corrector,
`C` = full system, `D` = full system without adaptive scope, and
`E` = transport only. This comparison uses the same fixed `f02` scene, seed,
and trajectory; it separates component contributions inside the prototype and
does not demonstrate cross-scene generalization.

- [Original closed-loop MP4](reproduction/fixed_f02/evidence/demo_large_angle_closed_loop.mp4)
- [Original five-way attribution MP4](reproduction/fixed_f02/evidence/attribution_5way_blinded.mp4)
- [OASIS without this project's modules](reproduction/fixed_f02/evidence/official_oasis_full_window.mp4)
- [Complete stage sheet](reproduction/fixed_f02/evidence/large_angle_closed_loop_contact.png)
- [Machine-readable three-seed results](reproduction/fixed_f02/evidence/multiseed_report.json)
- [Component attribution and ablations](reproduction/fixed_f02/evidence/attribution_report.json)

**Latest end-to-end HUD demo (July 2026)**

![Latest complete HUD demo](reproduction/research_2026_07/evidence/complete_hud_demo_contact.png)

This newer presentation assembles the complete fixed-scene interaction loop,
including the generated world frame and isolated traditional HUD layer. It is
an inspection artifact for the same deliberately narrow task, not a new
cross-scene result.

- [Latest complete HUD demo (MP4)](reproduction/research_2026_07/evidence/complete_hud_demo.mp4)
- [Latest cover frame](reproduction/research_2026_07/evidence/complete_hud_demo_cover.png)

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
state through two leave-and-return sequences. The results look pretty good. In
this fixed scene, the method maintained fairly stable agreement between the
object's visual state and logical state. After the destruction interaction,
the system correctly updated inventory and kept the object absent on the later
revisit. This result may at least show that combining a traditional state
machine with a generative world model is a feasible direction to explore and
optimize: the generative model creates an open and dynamic visual world, while
the state system provides a stable and verifiable logical foundation for
interaction.

### July 2026 research update

The original fixed-f02 release used same-source, reference-conditioned visual
diagnostics. The following extensions keep the deployment claim narrow, but
make its evidence and failure boundary clearer:

| Study | Result | Interpretation |
|---|---|---|
| Independent rendered Minecraft GT | Intact/destroyed ROI MAE improved **41.38% / 21.58%** on one newly evaluated trajectory | Scoring is independent of injected latents, but remains in the f02 arena |
| One-anchor memory | With no time-aligned test-trajectory bank, destroyed ROI/boundary improved **48.98% / 31.20%** right and **43.92% / 28.29%** left | A per-scene sparse calibration anchor is sufficient for these two paths |
| Independent 2×2 attribution | State only `37.23`, Coupler only `37.95`, sparse memory `17.10`, complete `14.92` destroyed ROI MAE | Local memory/transport is the primary mechanism; the learned stack adds smaller, consistent cleanup |
| Second scene and six-scene v7 study | f05 cleanup transfer and all four v7 Dev candidates were **NO-GO** | The current learned cleanup is not cross-scene or cross-material generalization |

![Independent-GT factorial attribution](reproduction/research_2026_07/evidence/phase2_factorial_right_contact.png)

The experiment record also identifies why the next work is harder than simply
adding more Adapter layers. A spatial State Spine blueprint contributes to
wall-background reconstruction relative to a matched collapsed-geometry
control, while State-Spine-aligned *oracle* residual transport improves RGB
boundary error. However, recursively transporting a model's own predicted
residual and a direction-shared canonical anchor both failed their locked
gates. These are useful negative results: projection is not the dominant
remaining error; local de-occlusion and stable continuous rollout memory are.

- [Research-update evidence and machine-readable reports](reproduction/research_2026_07/README.md)
- [Expanded results and limitations](docs/RESULTS_AND_LIMITATIONS.md)

## Limitations

Of course, this method still has clear limitations. The current experiment is
only validated on a fixed scene, a fixed object, and a limited interaction
trajectory. It cannot show that the system has cross-scene, cross-object, or
general 3D memory. The bridge relies on predefined states and local reference
information. When scene structure, camera motion, or the interaction type goes
far beyond the defined range, the generated frames can still drift, deform
locally, or leave unexpected visual residue.

The original evaluation is reference-conditioned. Its injected latent
references and RGB scoring targets are different tensors, but derive from the
same paired `f02` intact/destroyed images. A later evaluation adds independently
rendered Minecraft GT on an unseen f02 trajectory; this resolves the scoring
dependency for that trajectory, not the fixed-scene dependency of the system.

Put more simply, within some predefined range, the state machine can guarantee
that the logical result is correct, but it cannot completely remove the visual
instability of the generative model itself. For example, during large camera
changes or a revisit after the object is destroyed, there can still be brief
texture residue, edge artifacts, or even local structures resembling the
destroyed object. Improving visual stability under complex camera changes, and
extending the system to more scenes, objects, and interaction types, are the
main directions I need to think about next.

The three seeds test diffusion randomness only, not cross-scene
generalization. A second micro-scene and a six-Train/three-Dev visual-coupler
study both failed their locked visual-transfer gates. This remains an
**engineered, object-centric local visual-memory prototype**, not a learned
universal world-consistency solution.

## A final note

Finally, thank you to everyone who was willing to listen to my idea, talk with
me, and help me. Thank you to AI for making an ordinary kid's whimsical idea
possible. I only happened to become interested in this path, and I tried to
build a very simple prototype. But I believe that one day, if the fusion of
generative world models and traditional game systems can truly mature, it may
bring a very interesting game experience. If an OASIS-like virtual world from
*Ready Player One* can one day become real, I think I will be one of its loyal
players.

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
  research_2026_07/  Curated follow-up evidence and machine-readable reports
  research_2026_08/  Break/place presentation and H15 result visualization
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

The default branch intentionally retains the compact reproducible fixed-f02
release. The fuller research code and worklogs, including the ongoing
multi-scene and continuous-memory investigations, are preserved on the
[`release/state-spine-visual-coupler`](https://github.com/JANZeee/statespine-oasis/tree/release/state-spine-visual-coupler)
branch; the older history is also retained on
[`archive/full-experiment-history`](https://github.com/JANZeee/statespine-oasis/tree/archive/full-experiment-history).

## Documentation

- [Method](docs/METHOD.md)
- [Reproducibility](docs/REPRODUCIBILITY.md)
- [Results and limitations](docs/RESULTS_AND_LIMITATIONS.md)
- [Data, weights, and licensing](docs/DATA_AND_LICENSE.md)

Some historical Python class names remain unchanged for checkpoint
compatibility. In the current terminology, WorldBridge is the **State Spine**,
and the Spatial/State Adapter is the **Visual Coupler**.
