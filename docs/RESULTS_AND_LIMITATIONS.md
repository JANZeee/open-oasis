# Results and limitations

The canonical seed `2026071502` passed the fixed-scene pilot checks. Its
continuous ROI MAE decreased by 43.85% on the intact path and 23.37% on the
destroyed path relative to the keyframe-only baseline. Mean outside-path change
was 3.67 pixel levels. State logic recorded one destruction event, added one
inventory item, and maintained the expected state versions.

Across seeds `2026071502`, `2026071503`, and `2026071504`, the fixed-scene
report records:

- 100% intact-object detection in visible intact frames;
- 0% detected destroyed-state resurrection;
- 100% intact/destroyed A/B state classification;
- mean intact-path ROI reduction of 49.57%;
- mean destroyed-path ROI reduction of 28.69%.

These numbers are descriptive diagnostics for one scene, geometry, material,
object, tool, and slot. All seeds reuse the same paired f02 reference images.
The injection references and scoring targets are different tensors but derive
from that same pair. Consequently, the reports do not demonstrate independent
visual generalization, learned general 3D memory, or cross-scene performance.

The attribution study also records visible failure modes that task-coupled
metrics can miss, including transient destroyed-state block artifacts and
structured edge residuals. Blinded independent human ratings remain pending.
Use the original JSON reports under `reproduction/fixed_f02/evidence` for the
complete metrics and per-frame records.
