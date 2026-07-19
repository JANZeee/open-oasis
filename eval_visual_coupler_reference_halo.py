"""One-cell latent reference halo for the seed-2026071501 visual failure."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from eval_state_spine_visual_coupler_closed_loop import (
    KEY_STAGES,
    ROOT,
    load_fixed_scene,
    region_mae,
)
from eval_visual_coupler_latent_reference_projection import (
    MAXIMUM_OUTSIDE_EFFECT_MAE,
    MINIMUM_DESTROYED_MAE_REDUCTION,
    REFERENCE_STRENGTH,
    build_reference_bank,
    run_active,
)
from train_visual_coupler_reference_corrector import (
    MaskedLatentReferenceCorrector,
)
from video_io import write_video


SEED = 2026071501
OUTPUT = ROOT / "outputs/visual_coupler_f02_reference_halo_seed_2026071501"
BASELINE = ROOT / "outputs/visual_coupler_f02_reference_corrector_seed_2026071501"
CHECKPOINT = (
    ROOT / "outputs/visual_coupler_f02_reference_corrector_pilot/"
    "reference_corrector.pt")
HIGH_ERROR_THRESHOLD = 32
HIGH_ERROR_COMPONENT_MAX = 600
EVALUATION_REGION_DILATION = 91


def largest_high_error_component(frame, target, region) -> int:
    error = np.max(np.abs(
        frame.astype(np.int16) - target.astype(np.int16)), axis=-1)
    binary = ((error >= HIGH_ERROR_THRESHOLD) & region).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    return int(stats[1:, cv2.CC_STAT_AREA].max()) if count > 1 else 0


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    preregistration = {
        "single_algorithm_variable": (
            "dilate the latent background-reference projection mask by one "
            "18x32 latent cell; State Spine and v5 masks remain unchanged"),
        "seed": SEED,
        "reference_strength_unchanged": REFERENCE_STRENGTH,
        "minimum_destroyed_mae_reduction": MINIMUM_DESTROYED_MAE_REDUCTION,
        "maximum_outside_effect_mae": MAXIMUM_OUTSIDE_EFFECT_MAE,
        "high_error_threshold": HIGH_ERROR_THRESHOLD,
        "high_error_component_max": HIGH_ERROR_COMPONENT_MAX,
        "evaluation_region_dilation": EVALUATION_REGION_DILATION,
    }
    (OUTPUT / "preregistration.json").write_text(
        json.dumps(preregistration, indent=2) + "\n", encoding="utf-8")

    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu")
    corrector = MaskedLatentReferenceCorrector().to(device).eval()
    corrector.load_state_dict(payload["state_dict"], strict=True)
    reference_bank, _ = build_reference_bank(SEED)

    @torch.no_grad()
    def transform(reference, exact_mask):
        return corrector(
            reference.to(device), exact_mask.to(device)).detach().cpu()

    def one_cell_halo(exact_mask):
        return F.max_pool2d(exact_mask, 3, stride=1, padding=1)

    result = run_active(
        reference_bank, reference_transform=transform, seed=SEED,
        projection_mask_transform=one_cell_halo)
    scene = load_fixed_scene()
    baseline_frames = {
        "initial": np.asarray(Image.open(
            BASELINE / "corrected_initial_world.png").convert("RGB")),
        "intact_revisit": np.asarray(Image.open(
            BASELINE / "corrected_intact_revisit_world.png").convert("RGB")),
        "destroyed_now": np.asarray(Image.open(
            BASELINE / "baseline_17.png").convert("RGB")),
        "destroyed_revisit": np.asarray(Image.open(
            BASELINE / "baseline_30.png").convert("RGB")),
    }
    baseline_report = json.loads((BASELINE / "report.json").read_text())
    baseline_mean = float(baseline_report["baseline_destroyed_roi_mae_mean"])
    current_mean = mean(
        result["visual"][stage]["destroyed_roi_mae"]
        for stage in ("destroyed_now", "destroyed_revisit"))
    reduction = (baseline_mean - current_mean) / baseline_mean
    outside_region = ~cv2.dilate(
        scene.pixel_mask.astype(np.uint8), np.ones((31, 31), np.uint8),
        iterations=1).astype(bool)
    outside_effect = {
        stage: region_mae(
            result["keyframes"][stage], baseline_frames[stage], outside_region)
        for stage in KEY_STAGES
    }
    maximum_destroyed_outside = max(
        outside_effect["destroyed_now"], outside_effect["destroyed_revisit"])
    evaluation_region = cv2.dilate(
        scene.pixel_mask.astype(np.uint8),
        np.ones((EVALUATION_REGION_DILATION,
                 EVALUATION_REGION_DILATION), np.uint8),
        iterations=1).astype(bool)
    high_error_components = {
        stage: largest_high_error_component(
            result["keyframes"][stage], scene.gt_destroyed,
            evaluation_region)
        for stage in ("destroyed_now", "destroyed_revisit")
    }
    intact_equal = all(np.array_equal(
        result["keyframes"][stage], baseline_frames[stage])
        for stage in ("initial", "intact_revisit"))
    spine = result["state_spine"]
    checks = {
        "destroyed_mae_reduction_at_least_preregistered": (
            reduction >= MINIMUM_DESTROYED_MAE_REDUCTION),
        "outside_effect_at_most_preregistered": (
            maximum_destroyed_outside <= MAXIMUM_OUTSIDE_EFFECT_MAE),
        "high_error_components_at_most_preregistered": (
            max(high_error_components.values()) <= HIGH_ERROR_COMPONENT_MAX),
        "intact_path_bitwise_unchanged": intact_equal,
        "state_spine_pass": all(spine[key] for key in (
            "destroyed", "inventory_exactly_one",
            "destroyed_event_exactly_once", "state_version_correct")),
        "presentation_isolation": result["presentation_isolation"],
    }
    report = {
        "status": (
            "PASS_METRICS_PENDING_VISUAL" if all(checks.values())
            else "NO_GO_METRICS"),
        "scope": "fixed f02 seed 2026071501; current small-angle trajectory",
        "training_performed": False,
        "formal_holdout_accessed": False,
        "combined_visual_coupler_parameters": 160_593 + payload["parameters"],
        "baseline_destroyed_roi_mae_mean": baseline_mean,
        "current_destroyed_roi_mae_mean": current_mean,
        "relative_destroyed_mae_reduction": reduction,
        "visual": result["visual"],
        "outside_effect_vs_seed_matched_v5": outside_effect,
        "maximum_destroyed_outside_effect": maximum_destroyed_outside,
        "high_error_largest_components": high_error_components,
        "checks": checks,
        "visual_review_required": True,
    }
    for stage, frame in result["keyframes"].items():
        Image.fromarray(frame).save(OUTPUT / f"halo_{stage}_world.png")
    write_video(
        OUTPUT / "halo_reference_world.mp4",
        np.stack(result["world_frames"]), fps=8)
    write_video(
        OUTPUT / "demo_halo_reference.mp4",
        np.stack(result["presentation_frames"]), fps=8)
    (OUTPUT / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    del result["engine"]


if __name__ == "__main__":
    main()
