"""Check whether same-noise destroyed-prompt OASIS rollouts are aligned teachers.

This creates data only when the frozen original OASIS trajectories remain
registered outside an expanded target ROI.  It does not train or select a
Visual Coupler checkpoint.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from eval_state_spine_visual_coupler_closed_loop import (
    ROOT,
    SEED_BASE,
    create_engine,
    load_fixed_scene,
    run_episode,
)
from video_io import write_video


OUTPUT = ROOT / "outputs/visual_coupler_f02_aligned_teacher_pilot"
KEY_STAGES = ("destroyed_now", "destroyed_revisit")
MAX_EXPANDED_OUTSIDE_MAE = 8.0
MAX_TRANSLATION_PIXELS = 3.0
MIN_PHASE_RESPONSE = 0.50


def phase_alignment(left: np.ndarray, right: np.ndarray,
                    valid: np.ndarray) -> dict:
    left_gray = cv2.cvtColor(left, cv2.COLOR_RGB2GRAY).astype(np.float32)
    right_gray = cv2.cvtColor(right, cv2.COLOR_RGB2GRAY).astype(np.float32)
    window = valid.astype(np.float32)
    shift, response = cv2.phaseCorrelate(left_gray * window, right_gray * window)
    magnitude = float(np.hypot(*shift))
    return {
        "translation_xy": [float(shift[0]), float(shift[1])],
        "translation_magnitude_pixels": magnitude,
        "phase_response": float(response),
    }


def masked_mae(left: np.ndarray, right: np.ndarray, mask: np.ndarray) -> float:
    error = np.abs(left.astype(np.float32) - right.astype(np.float32))
    return float(error[mask].mean())


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    scene = load_fixed_scene()
    manifest = [
        json.loads(line)
        for line in (ROOT / "outputs/spatial_state_adapter_multiview_v3_train_pool/"
                     "multiview_manifest.jsonl").read_text(
                         encoding="utf-8").splitlines() if line
    ]
    destroyed_record = next(
        record for record in manifest
        if record["pair_id"] == "f02_initial_clean"
        and record["target_state_class"] == "destroyed")
    destroyed_scene = replace(
        scene, prompt_path=ROOT / destroyed_record["rgb_path"])

    engine, _, _ = create_engine("original_oasis")
    intact = run_episode(
        engine, "original_oasis", SEED_BASE, scene, keep_video=True)
    destroyed = run_episode(
        engine, "original_oasis", SEED_BASE, destroyed_scene, keep_video=True)
    del engine

    expanded = cv2.dilate(
        scene.pixel_mask.astype(np.uint8),
        np.ones((31, 31), np.uint8), iterations=1).astype(bool)
    valid = ~expanded
    stage_reports = {}
    payload = {}
    for stage in KEY_STAGES:
        intact_frame = intact["keyframes"][stage]
        teacher_frame = destroyed["keyframes"][stage]
        alignment = phase_alignment(intact_frame, teacher_frame, valid)
        outside_mae = masked_mae(
            intact_frame, teacher_frame, ~scene.pixel_mask)
        expanded_outside_mae = masked_mae(
            intact_frame, teacher_frame, valid)
        checks = {
            "expanded_outside_mae_at_most_limit": (
                expanded_outside_mae <= MAX_EXPANDED_OUTSIDE_MAE),
            "translation_at_most_limit": (
                alignment["translation_magnitude_pixels"]
                <= MAX_TRANSLATION_PIXELS),
            "phase_response_at_least_limit": (
                alignment["phase_response"] >= MIN_PHASE_RESPONSE),
        }
        stage_reports[stage] = {
            "outside_target_roi_mae": outside_mae,
            "expanded_outside_roi_mae": expanded_outside_mae,
            **alignment,
            "checks": checks,
            "eligible": all(checks.values()),
        }
        Image.fromarray(intact_frame).save(
            OUTPUT / f"{stage}_intact_prompt_oasis.png")
        Image.fromarray(teacher_frame).save(
            OUTPUT / f"{stage}_destroyed_prompt_teacher.png")
        difference = np.clip(np.abs(
            intact_frame.astype(np.int16)
            - teacher_frame.astype(np.int16)) * 4, 0, 255).astype(np.uint8)
        Image.fromarray(difference).save(
            OUTPUT / f"{stage}_difference_x4.png")
        payload[f"{stage}_intact_rgb"] = torch.from_numpy(intact_frame.copy())
        payload[f"{stage}_teacher_rgb"] = torch.from_numpy(teacher_frame.copy())
        payload[f"{stage}_intact_latent"] = intact["keylatents"][stage]
        payload[f"{stage}_teacher_latent"] = destroyed["keylatents"][stage]

    write_video(
        OUTPUT / "intact_prompt_original_oasis.mp4",
        np.stack(intact["video_world_frames"]), fps=8)
    write_video(
        OUTPUT / "destroyed_prompt_teacher_oasis.mp4",
        np.stack(destroyed["video_world_frames"]), fps=8)
    eligible = all(
        stage_reports[stage]["eligible"] for stage in KEY_STAGES)
    payload_path = OUTPUT / "paired_keyframes.pt"
    if eligible:
        torch.save(payload, payload_path)
    else:
        payload_path.unlink(missing_ok=True)
    report = {
        "status": "PASS_ALIGNED_TEACHER" if eligible else "NO_GO_UNALIGNED",
        "scope": "one seed, fixed f02, frozen original OASIS, same actions/noise",
        "seed": SEED_BASE,
        "thresholds_fixed_before_generation": {
            "maximum_expanded_outside_mae": MAX_EXPANDED_OUTSIDE_MAE,
            "maximum_translation_pixels": MAX_TRANSLATION_PIXELS,
            "minimum_phase_response": MIN_PHASE_RESPONSE,
        },
        "stages": stage_reports,
        "training_performed": False,
        "visual_coupler_used": False,
        "formal_holdout_accessed": False,
        "artifact": "paired_keyframes.pt" if eligible else None,
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
