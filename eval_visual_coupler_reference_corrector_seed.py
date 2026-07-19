"""Independent-seed validation for the frozen fixed-f02 reference corrector."""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
import torch
from PIL import Image

from eval_state_spine_visual_coupler_closed_loop import (
    KEY_STAGES,
    ROOT,
    create_engine,
    load_fixed_scene,
    region_mae,
    run_episode,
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


SEED = int(os.environ.get("REFERENCE_CORRECTOR_EVAL_SEED", "2026071501"))
OUTPUT = ROOT / f"outputs/visual_coupler_f02_reference_corrector_seed_{SEED}"
CHECKPOINT = (
    ROOT / "outputs/visual_coupler_f02_reference_corrector_pilot/"
    "reference_corrector.pt")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    preregistration = {
        "seed": SEED,
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "training_performed": False,
        "reference_strength_unchanged": REFERENCE_STRENGTH,
        "minimum_destroyed_mae_reduction": MINIMUM_DESTROYED_MAE_REDUCTION,
        "maximum_outside_effect_mae": MAXIMUM_OUTSIDE_EFFECT_MAE,
    }
    (OUTPUT / "preregistration.json").write_text(
        json.dumps(preregistration, indent=2) + "\n", encoding="utf-8")

    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    if payload.get("format") != (
            "state_spine_visual_coupler_reference_corrector_v1"):
        raise ValueError("unexpected reference corrector checkpoint")
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu")
    corrector = MaskedLatentReferenceCorrector().to(device).eval()
    corrector.load_state_dict(payload["state_dict"], strict=True)
    reference_bank, _ = build_reference_bank(SEED)
    scene = load_fixed_scene()

    baseline_engine, _, _ = create_engine("active")
    baseline = run_episode(
        baseline_engine, "active", SEED, scene, keep_video=True)
    del baseline_engine
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    @torch.no_grad()
    def transform(reference, mask):
        return corrector(
            reference.to(device), mask.to(device)).detach().cpu()

    corrected = run_active(
        reference_bank, reference_transform=transform, seed=SEED)
    baseline_mean = mean(
        baseline["visual"][stage]["destroyed_roi_mae"]
        for stage in ("destroyed_now", "destroyed_revisit"))
    corrected_mean = mean(
        corrected["visual"][stage]["destroyed_roi_mae"]
        for stage in ("destroyed_now", "destroyed_revisit"))
    reduction = (baseline_mean - corrected_mean) / baseline_mean
    expanded = cv2.dilate(
        scene.pixel_mask.astype(np.uint8), np.ones((31, 31), np.uint8),
        iterations=1).astype(bool)
    outside_effect = {
        stage: region_mae(
            corrected["keyframes"][stage], baseline["keyframes"][stage],
            ~expanded)
        for stage in KEY_STAGES
    }
    maximum_destroyed_outside = max(
        outside_effect["destroyed_now"], outside_effect["destroyed_revisit"])
    intact_equal = all(np.array_equal(
        corrected["keyframes"][stage], baseline["keyframes"][stage])
        for stage in ("initial", "intact_revisit"))
    spine = corrected["state_spine"]
    checks = {
        "destroyed_mae_reduction_at_least_preregistered": (
            reduction >= MINIMUM_DESTROYED_MAE_REDUCTION),
        "outside_effect_at_most_preregistered": (
            maximum_destroyed_outside <= MAXIMUM_OUTSIDE_EFFECT_MAE),
        "intact_path_bitwise_unchanged": intact_equal,
        "state_spine_pass": all(spine[key] for key in (
            "destroyed", "inventory_exactly_one",
            "destroyed_event_exactly_once", "state_version_correct")),
        "presentation_isolation": corrected["presentation_isolation"],
    }
    report = {
        "status": (
            "PASS_METRICS_PENDING_VISUAL" if all(checks.values())
            else "NO_GO_SEED"),
        "scope": "independent seed, fixed f02, current small-angle trajectory",
        "seed": SEED,
        "training_performed": False,
        "formal_holdout_accessed": False,
        "frozen_boundary": {
            "oasis_frozen": True,
            "vae_frozen": True,
            "combined_visual_coupler_parameters": (
                160_593 + payload["parameters"]),
        },
        "baseline_destroyed_roi_mae_mean": baseline_mean,
        "corrected_destroyed_roi_mae_mean": corrected_mean,
        "relative_destroyed_mae_reduction": reduction,
        "baseline_visual": baseline["visual"],
        "corrected_visual": corrected["visual"],
        "outside_effect_vs_seed_matched_v5": outside_effect,
        "maximum_destroyed_outside_effect": maximum_destroyed_outside,
        "checks": checks,
        "visual_review_required": True,
    }
    for stage, frame in corrected["keyframes"].items():
        Image.fromarray(frame).save(OUTPUT / f"corrected_{stage}_world.png")
    write_video(
        OUTPUT / "control_seed_matched_v5_world.mp4",
        np.stack(baseline["video_world_frames"]), fps=8)
    write_video(
        OUTPUT / "corrected_reference_world.mp4",
        np.stack(corrected["world_frames"]), fps=8)
    write_video(
        OUTPUT / "demo_corrected_reference.mp4",
        np.stack(corrected["presentation_frames"]), fps=8)
    (OUTPUT / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    del corrected["engine"]


if __name__ == "__main__":
    main()
