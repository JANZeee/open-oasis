"""Fixed-f02 large-angle State Spine–Visual Coupler closed-loop pilot.

This is deliberately one scene, one target, one tool and one inventory slot.
The target must leave the generated OASIS frame on both yaw arcs.  In the
object-transport condition, State Spine projects version-matched intact or
destroyed local latent memory throughout the visible path.  The component
ablation modes can independently disable the Coupler, reference transport,
corrector or adaptive scope.  All references act inside DDIM sampling, never
as RGB overlays.  OASIS, VAE and all learned modules are frozen at evaluation.
"""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.nn import functional as F

from open_oasis.state_spine.runtime import ProxyBridgeRuntime
from open_oasis.evaluation.closed_loop import (
    ROOT,
    _ui_state,
    action,
    create_engine,
    frame_state_metrics,
    load_fixed_scene,
    projected_patch_mask,
)
from open_oasis.evaluation.latent_reference import (
    REFERENCE_STRENGTH,
    destroyed_prompt_path,
    latent_mask_from_patch,
)
from open_oasis.presentation.renderer import HybridRenderer
from open_oasis.training.adaptive_scope import BoundedAdaptiveReferenceScope
from open_oasis.training.reference_corrector import MaskedLatentReferenceCorrector
from open_oasis.presentation.video_io import write_video
from open_oasis.state_spine.voxel_schema import KEY_IDX


DESTROYED_KEYFRAME_RECALL = os.environ.get(
    "DESTROYED_KEYFRAME_RECALL", "0") == "1"
OBJECT_MEMORY_TRANSPORT = os.environ.get(
    "OBJECT_MEMORY_TRANSPORT", "0") == "1"
VIEWPORT_COVERAGE_GATE = os.environ.get(
    "VIEWPORT_COVERAGE_GATE", "0") == "1"
ABLATION_VARIANT = os.environ.get("LARGE_ANGLE_ABLATION", "full")
VALID_ABLATIONS = {
    "full", "coupler_only", "transport_only", "no_corrector", "no_scope",
}
if ABLATION_VARIANT not in VALID_ABLATIONS:
    raise ValueError(
        f"unknown LARGE_ANGLE_ABLATION={ABLATION_VARIANT!r}; "
        f"expected one of {sorted(VALID_ABLATIONS)}")
COUPLER_ENABLED = ABLATION_VARIANT != "transport_only"
REFERENCE_PATH_ENABLED = ABLATION_VARIANT != "coupler_only"
CORRECTOR_ENABLED = (
    REFERENCE_PATH_ENABLED and ABLATION_VARIANT != "no_corrector")
SCOPE_ENABLED = REFERENCE_PATH_ENABLED and ABLATION_VARIANT != "no_scope"
TRANSPORT_ENABLED = OBJECT_MEMORY_TRANSPORT and REFERENCE_PATH_ENABLED
SEED = int(os.environ.get("LARGE_ANGLE_SEED", "2026071502"))
TURN_FRAMES = int(os.environ.get("LARGE_ANGLE_TURN_FRAMES", "19"))
BASE_CAMERA_ACTION = 0.30
CAMERA_ACTION = float(os.environ.get(
    "LARGE_ANGLE_CAMERA_ACTION", str(BASE_CAMERA_ACTION)))
CAMERA_DEGREES_PER_UNIT = 4.4 / BASE_CAMERA_ACTION
CAMERA_DEGREES_PER_FRAME = CAMERA_DEGREES_PER_UNIT * CAMERA_ACTION
SEED_SUFFIX = "" if SEED == 2026071502 else f"_seed_{SEED}"
TRAJECTORY_SUFFIX = (
    "" if TURN_FRAMES == 19 and CAMERA_ACTION == BASE_CAMERA_ACTION
    else f"_turn{TURN_FRAMES}_cam{CAMERA_ACTION:.2f}".replace(".", "p"))
RUN_SUFFIX = SEED_SUFFIX + TRAJECTORY_SUFFIX
OUTPUT_SUFFIX = RUN_SUFFIX + (
    "_coverage_gate" if VIEWPORT_COVERAGE_GATE else "") + (
    "" if ABLATION_VARIANT == "full"
    else f"_ablation_{ABLATION_VARIANT}")
OUTPUT = ROOT / (
    "outputs/visual_coupler_f02_large_angle_object_transport_pilot"
    + OUTPUT_SUFFIX
    if OBJECT_MEMORY_TRANSPORT else
    ("outputs/visual_coupler_f02_large_angle_tombstone_recall_pilot"
     + OUTPUT_SUFFIX
     if DESTROYED_KEYFRAME_RECALL else
     "outputs/visual_coupler_f02_large_angle_closed_loop_pilot"
     + OUTPUT_SUFFIX))
CORRECTOR_CHECKPOINT = (
    ROOT / "reproduction/fixed_f02/checkpoints/reference_corrector.pt")
SCOPE_CHECKPOINT = (
    ROOT / "reproduction/fixed_f02/checkpoints/adaptive_reference_scope.pt")
VIDEO_FPS = 9
MAXIMUM_INTACT_REVISIT_MAE = 30.0
MAXIMUM_DESTROYED_REVISIT_MAE = 20.0
MINIMUM_INTACT_PATH_REDUCTION = 0.10
MINIMUM_DESTROYED_PATH_REDUCTION = 0.10
MAXIMUM_OUTSIDE_PATH_EFFECT = 5.0
KEYFRAME_BASELINE = (
    ROOT / ("outputs/visual_coupler_f02_large_angle_tombstone_recall_pilot"
            + RUN_SUFFIX) /
    "large_angle_closed_loop_world.mp4")


def large_angle_trajectory() -> list[tuple[str, np.ndarray]]:
    steps = [("initial", action())]
    steps += [(f"turn_intact_{i + 1}", action(cameraY=CAMERA_ACTION))
              for i in range(TURN_FRAMES)]
    steps += [(f"return_intact_{i + 1}", action(cameraY=-CAMERA_ACTION))
              for i in range(TURN_FRAMES)]
    steps += [("intact_revisit", action())]
    steps += [(f"attack_{i + 1}", action(attack=1.0)) for i in range(3)]
    steps += [("destroyed_now", action())]
    steps += [(f"turn_destroyed_{i + 1}", action(cameraY=CAMERA_ACTION))
              for i in range(TURN_FRAMES)]
    steps += [(f"return_destroyed_{i + 1}", action(cameraY=-CAMERA_ACTION))
              for i in range(TURN_FRAMES)]
    steps += [("destroyed_revisit", action())]
    return steps


@torch.no_grad()
def build_large_reference_bank(steps):
    engine, _, _ = create_engine("original_oasis")
    engine.base_seed = SEED
    engine.reset(str(destroyed_prompt_path()))
    latents, frames = [], []
    for _, act in steps:
        result = engine.step(torch.from_numpy(act))
        latents.append(engine.latents[:, -1:].detach().cpu().clone())
        frames.append(result["frame"].copy())
    del engine
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return latents, frames


def dirt_component(frame: np.ndarray):
    """Fixed-scene diagnostic for a large brown target above the horizon."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
    yy = np.indices(hsv.shape[:2])[0]
    binary = ((hsv[:, :, 0] < 30) & (hsv[:, :, 1] > 80)
              & (hsv[:, :, 2] > 45) & (yy < 260)).astype(np.uint8)
    count, _, stats, centers = cv2.connectedComponentsWithStats(binary, 8)
    parts = []
    for index in range(1, count):
        x, y, width, height, area = map(int, stats[index])
        if area > 50 and y < 230 and height > 10:
            parts.append({
                "area": area,
                "bbox": [x, y, width, height],
                "center": [float(centers[index, 0]), float(centers[index, 1])],
            })
    return max(parts, key=lambda part: part["area"]) if parts else None


def target_like_component(component):
    """Reject wide ground strips while retaining the fixed 86x88 target."""
    if component is None:
        return None
    _, _, width, height = component["bbox"]
    aspect = width / max(height, 1)
    return component if (
        40 <= width <= 180 and 40 <= height <= 180 and .4 <= aspect <= 2.5
    ) else None


def warp_latent_reference(reference: torch.Tensor, base_mask: torch.Tensor,
                          current_mask: torch.Tensor) -> torch.Tensor:
    """Transport one local visual memory using State Spine mask geometry.

    The returned tensor is a full latent only for API compatibility.  Callers
    still project it strictly through ``current_mask`` (and an optional bounded
    scope), so no pixels outside the authoritative object neighborhood are
    directly recalled.
    """
    if reference.ndim != 5 or base_mask.shape[-2:] != reference.shape[-2:]:
        raise ValueError("reference/mask latent geometry mismatch")
    device, dtype = reference.device, reference.dtype
    base = base_mask.to(device=device, dtype=dtype).reshape(
        -1, 1, reference.shape[-2], reference.shape[-1])[:1]
    current = current_mask.to(device=device, dtype=dtype).reshape_as(base)
    base_mass = base.sum()
    current_mass = current.sum()
    if not bool(base_mass > 1e-6) or not bool(current_mass > 1e-6):
        raise ValueError("latent transport requires non-empty masks")
    height, width = reference.shape[-2:]
    ys, xs = torch.meshgrid(
        torch.arange(height, device=device, dtype=dtype),
        torch.arange(width, device=device, dtype=dtype), indexing="ij")

    def centroid(mask, mass):
        return ((xs * mask[0, 0]).sum() / mass,
                (ys * mask[0, 0]).sum() / mass)

    base_x, base_y = centroid(base, base_mass)
    current_x, current_y = centroid(current, current_mass)
    scale = torch.sqrt(current_mass / base_mass).clamp(.5, 2.0)
    input_x = base_x + (xs - current_x) / scale
    input_y = base_y + (ys - current_y) / scale
    grid = torch.stack((
        input_x * (2.0 / max(width - 1, 1)) - 1.0,
        input_y * (2.0 / max(height - 1, 1)) - 1.0,
    ), dim=-1)[None]
    batch, time, channels = reference.shape[:3]
    flat = reference.reshape(batch * time, channels, height, width)
    warped = F.grid_sample(
        flat, grid.expand(batch * time, -1, -1, -1),
        mode="bilinear", padding_mode="border", align_corners=True)
    return warped.reshape_as(reference)


def projected_pixel_reference(scene, snapshot, source):
    """Return State Spine-projected pixel mask and paired fixed-scene target."""
    projection = snapshot["target_projection"]
    if not projection.get("in_frustum", False):
        return None, None
    base = scene.base_projection
    scale = float(np.clip(
        base["depth"] / max(projection["depth"], 1.0e-6), .5, 2.0))
    center_x, center_y = scene.mask_center_xy
    next_x = center_x + (projection["x"] - base["x"]) * 640.0 / 2.0
    next_y = center_y + (projection["y"] - base["y"]) * 360.0 / 2.0
    transform = np.array(
        [[scale, 0.0, next_x - scale * center_x],
         [0.0, scale, next_y - scale * center_y]], np.float32)
    mask = cv2.warpAffine(
        scene.pixel_mask.astype(np.float32), transform, (640, 360),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    target = cv2.warpAffine(
        source, transform, (640, 360), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101)
    return mask > .05, target


def projected_viewport_coverage(scene, snapshot) -> float:
    """Fraction of the projected object footprint still inside the viewport.

    Unlike the State Spine's center-point ``in_frustum`` flag, this uses the
    full fixed-scene object mask.  It therefore tapers reference transport as
    the object exits the image instead of applying full strength until the
    center crosses the boundary.  This is deterministic geometry, not a new
    learned module.
    """
    projection = snapshot["target_projection"]
    if projection["depth"] <= 1.0e-6:
        return 0.0
    base = scene.base_projection
    scale = float(np.clip(
        base["depth"] / max(projection["depth"], 1.0e-6), .5, 2.0))
    center_x, center_y = scene.mask_center_xy
    next_x = center_x + (projection["x"] - base["x"]) * 640.0 / 2.0
    next_y = center_y + (projection["y"] - base["y"]) * 360.0 / 2.0
    transform = np.array(
        [[scale, 0.0, next_x - scale * center_x],
         [0.0, scale, next_y - scale * center_y]], np.float32)
    clipped = cv2.warpAffine(
        scene.pixel_mask.astype(np.float32), transform, (640, 360),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    expected_mass = float(scene.pixel_mask.sum()) * scale * scale
    return float(np.clip(clipped.sum() / max(expected_mass, 1.0), 0.0, 1.0))


def projected_overlap_patch_mask(scene, snapshot) -> torch.Tensor:
    """Project the clipped object footprint even after its center exits."""
    projection = snapshot["target_projection"]
    if projection["depth"] <= 1.0e-6:
        return torch.zeros_like(scene.patch_mask)
    base = scene.base_projection
    scale = float(np.clip(
        base["depth"] / max(projection["depth"], 1.0e-6), .5, 2.0))
    center_x, center_y = scene.mask_center_xy
    next_x = center_x + (projection["x"] - base["x"]) * 640.0 / 2.0
    next_y = center_y + (projection["y"] - base["y"]) * 360.0 / 2.0
    transform = np.array(
        [[scale, 0.0, next_x - scale * center_x],
         [0.0, scale, next_y - scale * center_y]], np.float32)
    clipped = cv2.warpAffine(
        scene.pixel_mask.astype(np.float32), transform, (640, 360),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    patch = cv2.resize(clipped, (16, 9), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(np.clip(patch, 0.0, 1.0)).float()


def read_video_rgb(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    capture.release()
    return frames


def path_metrics(frames, steps, scene):
    spine = ProxyBridgeRuntime(
        target_block=2, selected_hotbar_slot=4,
        camera_degrees_per_unit=CAMERA_DEGREES_PER_UNIT)
    rows = {"intact": [], "destroyed": []}
    masks = []
    for frame, (stage, act) in zip(frames, steps):
        transition = spine.step(act)
        state = "intact" if transition.snapshot["target_present"] else "destroyed"
        source = scene.gt_intact if state == "intact" else scene.gt_destroyed
        mask, target = projected_pixel_reference(scene, transition.snapshot, source)
        masks.append(mask)
        if mask is not None and bool(mask.any()) and not stage.startswith("attack_"):
            rows[state].append({
                "stage": stage,
                "roi_mae": float(np.abs(
                    frame.astype(np.float32) - target.astype(np.float32)
                )[mask].mean()),
            })
    return rows, masks


def ground_gradient_energy(frame: np.ndarray) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY).astype(np.float32)
    roi = gray[190:340, 40:600]
    gx = cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.mean(np.sqrt(gx * gx + gy * gy)))


def write_contact_sheet(path: Path, frames, steps):
    picks = [0, 5, 10, 15, 19, 24, 29, 34, 38, 39,
             40, 42, 43, 48, 53, 58, 62, 67, 72, 77, 81, 82]
    thumb = (256, 144)
    columns = 6
    rows = (len(picks) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * thumb[0], rows * 166), "white")
    draw = ImageDraw.Draw(canvas)
    for tile, index in enumerate(picks):
        x = tile % columns * thumb[0]
        y = tile // columns * 166
        canvas.paste(Image.fromarray(frames[index]).resize(thumb), (x, y + 20))
        draw.text((x + 3, y + 3), f"{index} {steps[index][0]}", fill="black")
    canvas.save(path)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    steps = large_angle_trajectory()
    preregistration = {
        "scope": "fixed f02, one target/tool/slot, one seed pilot",
        "seed": SEED,
        "frames": len(steps),
        "video_fps": VIDEO_FPS,
        "video_seconds": len(steps) / VIDEO_FPS,
        "turn_frames_each_arc": TURN_FRAMES,
        "camera_action": CAMERA_ACTION,
        "state_spine_degrees_per_frame": CAMERA_DEGREES_PER_FRAME,
        "worldmem_max_gain": 1.0,
        "ablation_variant": ABLATION_VARIANT,
        "coupler_enabled": COUPLER_ENABLED,
        "reference_path_enabled": REFERENCE_PATH_ENABLED,
        "reference_corrector_enabled": CORRECTOR_ENABLED,
        "adaptive_scope_enabled": SCOPE_ENABLED,
        "intact_identity_reference": "initial OASIS latent at aligned revisit only",
        "destroyed_reference": (
            "time-aligned frozen-OASIS background + frozen corrector + "
            "frozen bounded adaptive scope"),
        "single_algorithm_variable": (
            "multiply object-transport strength by the full projected "
            "viewport coverage and use the clipped overlap mask"
            if VIEWPORT_COVERAGE_GATE else
            "continuously transport version-matched intact/tombstone local "
            "latent memory with State Spine projection"
            if OBJECT_MEMORY_TRANSPORT else
            ("recall the destroyed_now tombstone latent at the fully aligned "
             "destroyed revisit" if DESTROYED_KEYFRAME_RECALL else
             "none; baseline large-angle closed loop")),
        "destroyed_keyframe_recall": DESTROYED_KEYFRAME_RECALL,
        "object_memory_transport": TRANSPORT_ENABLED,
        "viewport_coverage_gate": VIEWPORT_COVERAGE_GATE,
        "object_memory_transport_definition": (
            "State Spine centroid/scale warp of the version-matched local "
            "latent memory; projection remains limited by the current mask; "
            "optional strength taper uses projected viewport coverage"),
        "minimum_intact_path_mae_reduction": MINIMUM_INTACT_PATH_REDUCTION,
        "minimum_destroyed_path_mae_reduction": MINIMUM_DESTROYED_PATH_REDUCTION,
        "maximum_outside_path_effect": MAXIMUM_OUTSIDE_PATH_EFFECT,
        "paired_keyframe_only_baseline": str(KEYFRAME_BASELINE.relative_to(ROOT)),
        "latent_reference_strength": REFERENCE_STRENGTH,
        "maximum_intact_revisit_mae": MAXIMUM_INTACT_REVISIT_MAE,
        "maximum_destroyed_revisit_mae": MAXIMUM_DESTROYED_REVISIT_MAE,
        "formal_holdout_accessed": False,
    }
    (OUTPUT / "preregistration.json").write_text(
        json.dumps(preregistration, indent=2) + "\n", encoding="utf-8")

    corrector_payload = torch.load(
        CORRECTOR_CHECKPOINT, map_location="cpu", weights_only=True)
    scope_payload = torch.load(
        SCOPE_CHECKPOINT, map_location="cpu", weights_only=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    corrector = None
    if CORRECTOR_ENABLED:
        corrector = MaskedLatentReferenceCorrector().to(device).eval()
        corrector.load_state_dict(corrector_payload["state_dict"], strict=True)
        corrector.requires_grad_(False)
    scope = None
    if SCOPE_ENABLED:
        scope = BoundedAdaptiveReferenceScope().to(device).eval()
        scope.load_state_dict(scope_payload["state_dict"], strict=True)
        scope.requires_grad_(False)
    if REFERENCE_PATH_ENABLED:
        reference_bank, reference_frames = build_large_reference_bank(steps)
    else:
        reference_bank, reference_frames = [], []

    scene = load_fixed_scene()
    engine_mode = "active" if COUPLER_ENABLED else "coupler_off"
    engine, trained_gate, v5_parameters = create_engine(engine_mode)
    applied_coupler_gate = trained_gate if COUPLER_ENABLED else 0.0
    if not REFERENCE_PATH_ENABLED:
        # Coupler-only means no external latent memory path, including
        # state-aware WorldMem. The autoregressive OASIS context remains.
        engine.memory = False
    engine.mem_max_gain = 1.0
    engine.base_seed = SEED
    engine.reset(str(scene.prompt_path))
    initial_identity_latent = engine.latents[:, -1:].detach().clone()
    spine = ProxyBridgeRuntime(
        target_block=2, selected_hotbar_slot=4,
        camera_degrees_per_unit=CAMERA_DEGREES_PER_UNIT)
    renderer = HybridRenderer()
    world_frames, presentation_frames = [], []
    keyframes = {}
    trace = []
    oasis_seconds, spine_ms = [], []
    destruction_events = 0
    previous_version = 0
    version_ok = True
    isolation_ok = True
    background_reference_frames = 0
    identity_reference_frames = 0
    tombstone_reference_frames = 0
    destroyed_identity_latent = None
    destroyed_identity_mask = None
    transported_intact_frames = 0
    transported_destroyed_frames = 0

    for frame_index, (stage, act) in enumerate(steps):
        pre_hit = spine.last_transition.snapshot["center_hit"]
        transition = spine.step(act)
        spine_ms.append(float(transition.result.step_ms))
        events = [event.kind for event in transition.result.events]
        destruction_events += events.count("block_destroyed")
        changed = bool(events) or bool(
            act[KEY_IDX["cameraX"]] or act[KEY_IDX["cameraY"]])
        expected_version = previous_version + int(changed)
        version_ok &= transition.result.state_version == expected_version
        previous_version = transition.result.state_version
        patch = (
            projected_overlap_patch_mask(scene, transition.snapshot)
            if VIEWPORT_COVERAGE_GATE else
            projected_patch_mask(scene, transition.snapshot))
        engine.set_next_spatial_state_condition(transition.vector, patch)
        latent_mask = latent_mask_from_patch(patch)
        viewport_coverage = projected_viewport_coverage(
            scene, transition.snapshot)
        transport_strength = REFERENCE_STRENGTH * (
            viewport_coverage if VIEWPORT_COVERAGE_GATE else 1.0)
        intact_motion = (
            stage.startswith("turn_intact_")
            or stage.startswith("return_intact_")
            or stage == "intact_revisit")
        destroyed_motion = (
            stage.startswith("turn_destroyed_")
            or stage.startswith("return_destroyed_")
            or stage == "destroyed_revisit")
        if (TRANSPORT_ENABLED and intact_motion
                and transition.snapshot["target_present"]
                and bool(torch.count_nonzero(patch).item())):
            transported = warp_latent_reference(
                initial_identity_latent,
                latent_mask_from_patch(scene.patch_mask), latent_mask)
            engine.set_next_latent_reference(
                transported, latent_mask, strength=transport_strength)
            transported_intact_frames += 1
            identity_reference_frames += int(stage == "intact_revisit")
        elif (TRANSPORT_ENABLED and destroyed_motion
              and destroyed_identity_latent is not None
              and bool(torch.count_nonzero(patch).item())):
            transported = warp_latent_reference(
                destroyed_identity_latent, destroyed_identity_mask, latent_mask)
            engine.set_next_latent_reference(
                transported, latent_mask, strength=transport_strength,
                adaptive_scope=scope if SCOPE_ENABLED else None)
            transported_destroyed_frames += 1
            tombstone_reference_frames += int(stage == "destroyed_revisit")
        elif REFERENCE_PATH_ENABLED and stage == "intact_revisit":
            engine.set_next_latent_reference(
                initial_identity_latent, latent_mask,
                strength=REFERENCE_STRENGTH)
            identity_reference_frames += 1
        elif (REFERENCE_PATH_ENABLED and stage == "destroyed_revisit"
              and DESTROYED_KEYFRAME_RECALL
              and destroyed_identity_latent is not None):
            engine.set_next_latent_reference(
                destroyed_identity_latent, latent_mask,
                strength=REFERENCE_STRENGTH)
            tombstone_reference_frames += 1
        elif (REFERENCE_PATH_ENABLED
              and not transition.snapshot["target_present"]
              and bool(torch.count_nonzero(patch).item())):
            reference = reference_bank[frame_index].to(device)
            if CORRECTOR_ENABLED:
                reference = corrector(
                    reference, latent_mask.to(device)).detach()
            engine.set_next_latent_reference(
                reference, latent_mask, strength=REFERENCE_STRENGTH,
                adaptive_scope=scope if SCOPE_ENABLED else None)
            background_reference_frames += 1

        result = engine.step(torch.from_numpy(act))
        oasis_seconds.append(float(result["seconds_raw"]))
        world = result["frame"].copy()
        if stage == "destroyed_now":
            destroyed_identity_latent = engine.latents[:, -1:].detach().clone()
            destroyed_identity_mask = latent_mask.detach().clone()
        latent_before = engine.latents[:, -1:].detach().cpu().clone()
        world_before = world.copy()
        presented = renderer.compose(
            world, _ui_state(
                transition.snapshot, act[KEY_IDX["attack"]] > .5),
            frame_index=frame_index)
        isolation_ok &= bool(np.array_equal(world, world_before))
        isolation_ok &= bool(torch.equal(
            engine.latents[:, -1:].detach().cpu(), latent_before))
        world_frames.append(world)
        presentation_frames.append(presented)
        if stage in {"initial", "turn_intact_19", "intact_revisit",
                     "attack_3", "destroyed_now", "turn_destroyed_19",
                     "destroyed_revisit"}:
            keyframes[stage] = world.copy()
        trace.append({
            "index": frame_index,
            "stage": stage,
            "target_present": bool(transition.snapshot["target_present"]),
            "target_in_frustum": bool(
                transition.snapshot["target_projection"]["in_frustum"]),
            "projected_viewport_coverage": viewport_coverage,
            "transport_strength": transport_strength,
            "center_hit_instance": int(
                transition.snapshot["center_hit"]["instance_id"]),
            "pre_step_hit_instance": int(pre_hit["instance_id"]),
            "inventory": {str(key): int(value) for key, value in
                          transition.snapshot["inventory"].items()},
            "state_version": int(transition.snapshot["state_version"]),
            "events": events,
            "identity_reference": stage == "intact_revisit",
            "transported_intact_reference": bool(
                TRANSPORT_ENABLED and intact_motion
                and transition.snapshot["target_present"]
                and torch.count_nonzero(patch).item()),
            "transported_destroyed_reference": bool(
                TRANSPORT_ENABLED and destroyed_motion
                and destroyed_identity_latent is not None
                and torch.count_nonzero(patch).item()),
            "background_reference": bool(
                not transition.snapshot["target_present"]
                and torch.count_nonzero(patch).item()),
            "memory_events_cumulative": int(engine.mem_events),
        })

    metrics = {
        stage: frame_state_metrics(keyframes[stage], scene)
        for stage in ("initial", "intact_revisit", "destroyed_now",
                      "destroyed_revisit")
    }
    final = spine.last_transition.snapshot
    components = {
        stage: dirt_component(keyframes[stage])
        for stage in ("initial", "turn_intact_19", "intact_revisit",
                      "destroyed_now", "turn_destroyed_19",
                      "destroyed_revisit")
    }
    target_like_components = {
        stage: target_like_component(component)
        for stage, component in components.items()
    }
    if OBJECT_MEMORY_TRANSPORT:
        if not KEYFRAME_BASELINE.exists():
            raise FileNotFoundError(
                f"paired keyframe-only baseline missing: {KEYFRAME_BASELINE}")
        baseline_frames = read_video_rgb(KEYFRAME_BASELINE)
        if len(baseline_frames) != len(world_frames):
            raise RuntimeError(
                f"baseline frame count {len(baseline_frames)} != {len(world_frames)}")
    else:
        # The keyframe-only run is the paired baseline.  It must not require
        # its own output video to pre-exist (the canonical directory happened
        # to mask this self-reference because an older result was present).
        baseline_frames = [frame.copy() for frame in world_frames]
    current_path, projected_masks = path_metrics(world_frames, steps, scene)
    baseline_path, _ = path_metrics(baseline_frames, steps, scene)

    def summarize_path(rows):
        values = [row["roi_mae"] for row in rows]
        return {
            "frames": len(values),
            "mean_roi_mae": mean(values),
            "maximum_roi_mae": max(values),
            "rows": rows,
        }

    current_path_summary = {
        state: summarize_path(rows) for state, rows in current_path.items()}
    baseline_path_summary = {
        state: summarize_path(rows) for state, rows in baseline_path.items()}
    path_reduction = {
        state: (
            baseline_path_summary[state]["mean_roi_mae"]
            - current_path_summary[state]["mean_roi_mae"]
        ) / baseline_path_summary[state]["mean_roi_mae"]
        for state in ("intact", "destroyed")
    }
    outside_path_effect = []
    for current, baseline, mask in zip(
            world_frames, baseline_frames, projected_masks):
        if mask is None:
            outside = np.ones(current.shape[:2], dtype=bool)
        else:
            expanded = cv2.dilate(
                mask.astype(np.uint8), np.ones((31, 31), np.uint8),
                iterations=1).astype(bool)
            outside = ~expanded
        outside_path_effect.append(float(np.abs(
            current.astype(np.float32) - baseline.astype(np.float32)
        )[outside].mean()))
    destroyed_indices = [
        index for index, (stage, _) in enumerate(steps)
        if (stage == "destroyed_now" or stage == "destroyed_revisit"
            or stage.startswith("turn_destroyed_")
            or stage.startswith("return_destroyed_"))
    ]
    gradient_energy = {
        "keyframe_only_baseline_mean": mean(
            ground_gradient_energy(baseline_frames[index])
            for index in destroyed_indices),
        "object_transport_mean": mean(
            ground_gradient_energy(world_frames[index])
            for index in destroyed_indices),
    }
    gradient_energy["relative_change"] = (
        gradient_energy["object_transport_mean"]
        / gradient_energy["keyframe_only_baseline_mean"] - 1.0)
    continuous_metrics = {
        "keyframe_only_baseline": baseline_path_summary,
        "object_transport": current_path_summary,
        "relative_path_mae_reduction": path_reduction,
        "outside_path_effect_mean": mean(outside_path_effect),
        "outside_path_effect_maximum": max(outside_path_effect),
        "destroyed_ground_gradient_energy": gradient_energy,
    }
    checks = {
        "intact_away_state_spine_out_of_frustum": (
            not trace[TURN_FRAMES]["target_in_frustum"]),
        "intact_away_generated_target_absent": (
            target_like_components["turn_intact_19"] is None),
        "intact_revisit_center_hit": (
            trace[2 * TURN_FRAMES + 1]["center_hit_instance"] == 100),
        "intact_revisit_classified_intact": (
            metrics["intact_revisit"]["classified_state"] == "intact"),
        "intact_revisit_mae_at_most_preregistered": (
            metrics["intact_revisit"]["intact_roi_mae"]
            <= MAXIMUM_INTACT_REVISIT_MAE),
        "destruction_event_exactly_once": destruction_events == 1,
        "inventory_exactly_plus_one": final["inventory"].get(2, 0) == 1,
        "state_version_correct": bool(version_ok),
        "destroyed_away_state_spine_out_of_frustum": (
            not next(row for row in trace
                     if row["stage"] == "turn_destroyed_19")["target_in_frustum"]),
        "destroyed_away_generated_target_absent": (
            target_like_components["turn_destroyed_19"] is None),
        "destroyed_revisit_classified_destroyed": (
            metrics["destroyed_revisit"]["classified_state"] == "destroyed"),
        "destroyed_revisit_mae_at_most_preregistered": (
            metrics["destroyed_revisit"]["destroyed_roi_mae"]
            <= MAXIMUM_DESTROYED_REVISIT_MAE),
        "destroyed_revisit_no_dirt_component": (
            target_like_components["destroyed_revisit"] is None),
        "presentation_isolation": bool(isolation_ok),
    }
    if OBJECT_MEMORY_TRANSPORT:
        checks.update({
            "intact_path_mae_reduction_at_least_preregistered": (
                path_reduction["intact"] >= MINIMUM_INTACT_PATH_REDUCTION),
            "destroyed_path_mae_reduction_at_least_preregistered": (
                path_reduction["destroyed"] >= MINIMUM_DESTROYED_PATH_REDUCTION),
            "outside_path_effect_at_most_preregistered": (
                mean(outside_path_effect) <= MAXIMUM_OUTSIDE_PATH_EFFECT),
        })
    installed_parameters = (
        v5_parameters + int(corrector_payload["parameters"])
        + int(scope_payload["parameters"]))
    enabled_parameters = (
        (v5_parameters if COUPLER_ENABLED else 0)
        + (int(corrector_payload["parameters"]) if CORRECTOR_ENABLED else 0)
        + (int(scope_payload["parameters"]) if SCOPE_ENABLED else 0))
    report = {
        "status": (
            "PASS_LARGE_ANGLE_PILOT" if all(checks.values())
            else "NO_GO_LARGE_ANGLE_PILOT"),
        "scope": preregistration["scope"],
        "formal_holdout_accessed": False,
        "ablation": {
            "variant": ABLATION_VARIANT,
            "coupler_enabled": COUPLER_ENABLED,
            "reference_path_enabled": REFERENCE_PATH_ENABLED,
            "reference_corrector_enabled": CORRECTOR_ENABLED,
            "adaptive_scope_enabled": SCOPE_ENABLED,
            "worldmem_enabled": bool(engine.memory),
        },
        "metric_independence": {
            "classification": "reference-conditioned diagnostic",
            "independent_visual_evaluation": False,
            "reason": (
                "the injected latent references and the RGB scoring targets "
                "are different tensors but originate from the same paired "
                "f02 intact/destroyed Minecraft images"),
        },
        "frozen_boundary": {
            "oasis_frozen": True,
            "vae_frozen": True,
            "reference_corrector_frozen": True,
            "adaptive_scope_frozen": True,
            "v5_visual_coupler_trained_gate": trained_gate,
            "v5_visual_coupler_applied_gate": applied_coupler_gate,
            "installed_learned_parameters": installed_parameters,
            "enabled_learned_parameters": enabled_parameters,
            "under_one_million": installed_parameters < 1_000_000,
        },
        "metrics": metrics,
        "components": components,
        "target_like_components": target_like_components,
        "continuous_metrics": continuous_metrics,
        "state_spine": {
            "destruction_events": destruction_events,
            "final_inventory": {str(key): int(value) for key, value in
                                final["inventory"].items()},
            "final_state_version": int(final["state_version"]),
            "version_correct": bool(version_ok),
            "step_ms_mean": mean(spine_ms),
        },
        "inference": {
            "oasis_seconds_mean": mean(oasis_seconds),
            "memory_events": int(engine.mem_events),
            "identity_reference_frames": identity_reference_frames,
            "tombstone_reference_frames": tombstone_reference_frames,
            "background_reference_frames": background_reference_frames,
            "transported_intact_frames": transported_intact_frames,
            "transported_destroyed_frames": transported_destroyed_frames,
        },
        "checks": checks,
        "visual_review_required": True,
        "trace": trace,
    }
    for stage, frame in keyframes.items():
        Image.fromarray(frame).save(OUTPUT / f"{stage}_world.png")
    if reference_frames:
        write_video(
            OUTPUT / "control_destroyed_prompt_original_oasis.mp4",
            np.stack(reference_frames), fps=VIDEO_FPS)
    write_video(
        OUTPUT / "large_angle_closed_loop_world.mp4",
        np.stack(world_frames), fps=VIDEO_FPS)
    write_video(
        OUTPUT / "demo_large_angle_closed_loop.mp4",
        np.stack(presentation_frames), fps=VIDEO_FPS)
    write_contact_sheet(
        OUTPUT / "large_angle_closed_loop_contact.png", world_frames, steps)
    (OUTPUT / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "metrics": metrics,
        "components": components,
        "state_spine": report["state_spine"],
        "inference": report["inference"],
        "continuous_metrics": continuous_metrics,
        "checks": checks,
    }, indent=2))


if __name__ == "__main__":
    main()
