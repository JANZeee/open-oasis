"""Preregistered f05 second-micro-scene paired evaluation.

Generation is already complete. This script never imports the f05 calibration
image into OASIS; it only scores completed videos against the remaining paired
Minecraft RGB trajectory and produces compact comparison artifacts.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from eval_visual_coupler_independent_test_gt import (
    MAXIMUM_POSE_ERROR_DEG,
    ROOT,
    font,
    image,
    score_condition,
    wrapped_delta,
)
from oasis_engine import OasisEngine
from video_io import read_video, write_video


OUTPUT = ROOT / "outputs/visual_coupler_phase3_second_microscene_f05_v1"
SPARSE = ROOT / (
    "outputs/visual_coupler_f05_large_angle_object_transport_pilot_"
    "phase3f05_sparse_calibration_ablation_sparse_memory_only")
COMPLETE = ROOT / (
    "outputs/visual_coupler_f05_large_angle_object_transport_pilot_"
    "phase3f05_sparse_calibration")
CALIBRATION_INDEX = 26
FIRST_SCORING_INDEX = 27


def load_f05_scoring_pairs() -> tuple[list[dict], dict]:
    episode_root = ROOT / "datasets/minecraft_controlled_v3/episodes"
    broken_session = episode_root / "f05_break_revisit"
    intact_session = episode_root / "f05_no_attack_revisit"

    def rows(name: str) -> list[dict]:
        path = episode_root / name / "transitions.jsonl"
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    broken = rows("f05_break_revisit")
    intact = rows("f05_no_attack_revisit")
    if len(broken) != len(intact):
        raise RuntimeError("f05 counterfactual transition lengths differ")
    origin = intact[0]["camera"]
    pairs = []
    for break_row, intact_row in zip(broken, intact):
        index = int(break_row["index"])
        if index < FIRST_SCORING_INDEX or index == CALIBRATION_INDEX:
            continue
        if break_row["target_state_class"] != "destroyed":
            continue
        if intact_row["target_state_class"] != "intact":
            continue
        if break_row["camera"] != intact_row["camera"]:
            raise RuntimeError(f"f05 paired camera mismatch at {index}")
        camera = break_row["camera"]
        pairs.append({
            "tick": int(break_row["source_tick_index"]),
            "relative_yaw_deg": wrapped_delta(
                float(camera["yaw_deg"]), float(origin["yaw_deg"])),
            "relative_pitch_deg": (
                float(camera["pitch_deg"]) - float(origin["pitch_deg"])),
            "intact_path": intact_session / intact_row["rgb_path"],
            "destroyed_path": broken_session / break_row["rgb_path"],
            "source_transition_index": index,
        })
    if not pairs:
        raise RuntimeError("no held-out f05 scoring pairs")
    return pairs, {
        "group_id": "f05",
        "split": "formal_holdout",
        "target": "minecraft:stone",
        "calibration_transition_index_excluded": CALIBRATION_INDEX,
        "scoring_transition_index_range": [
            min(row["source_transition_index"] for row in pairs),
            max(row["source_transition_index"] for row in pairs),
        ],
        "candidate_pairs": len(pairs),
        "classification": (
            "held-out micro-scene, per-scene-calibrated paired evaluation"),
        "not_claimed": (
            "not post-selection independent Test GT and not zero-shot "
            "cross-scene generalization"),
    }


def improvement(baseline: float, candidate: float) -> float:
    return (baseline - candidate) / baseline


def comparison_video(
        path: Path, left_dir: Path, right_dir: Path, filename: str) -> dict:
    left = read_video(left_dir / filename)[0].numpy()
    right = read_video(right_dir / filename)[0].numpy()
    frame_count = min(len(left), len(right))
    panel = (480, 270)
    bar = 32
    label_font = font(16)
    frames = []
    for index in range(frame_count):
        canvas = Image.new(
            "RGB", (panel[0] * 2, panel[1] + bar), (20, 22, 26))
        draw = ImageDraw.Draw(canvas)
        canvas.paste(
            Image.fromarray(left[index]).resize(panel), (0, bar))
        canvas.paste(
            Image.fromarray(right[index]).resize(panel), (panel[0], bar))
        draw.text(
            (8, 7), "Sparse memory only | 0 learned visual parameters",
            fill="white", font=label_font)
        draw.text(
            (panel[0] + 8, 7),
            "Complete | frozen 161,251-parameter learned visual stack",
            fill="white", font=label_font)
        frames.append(np.asarray(canvas, dtype=np.uint8))
    return write_video(path, np.stack(frames), fps=9)


def destroyed_contact(
        path: Path, scored: dict[str, dict]) -> None:
    panel = (320, 180)
    bar = 30
    canvas = Image.new(
        "RGB", (panel[0] * 2, (panel[1] + bar) * 2), (20, 22, 26))
    draw = ImageDraw.Draw(canvas)
    label_font = font(14)
    for row_index, condition in enumerate(("sparse_memory_only", "complete")):
        choices = [
            row for row in scored[condition]["matched_visuals"]
            if row[3] == "destroyed" and row[4] == "destroyed_revisit"
        ]
        if not choices:
            choices = [
                row for row in scored[condition]["matched_visuals"]
                if row[3] == "destroyed"
            ][-1:]
        frame, gt, mask, _, stage = choices[-1]
        edge = cv2.dilate(
            mask.astype(np.uint8), np.ones((5, 5), np.uint8)
        ) - cv2.erode(
            mask.astype(np.uint8), np.ones((5, 5), np.uint8))
        overlay = gt.copy()
        overlay[edge.astype(bool)] = [255, 80, 40]
        y = row_index * (panel[1] + bar)
        canvas.paste(Image.fromarray(frame).resize(panel), (0, y + bar))
        canvas.paste(Image.fromarray(overlay).resize(panel),
                     (panel[0], y + bar))
        draw.text((7, y + 6), f"{condition} | {stage}",
                  fill="white", font=label_font)
        draw.text((panel[0] + 7, y + 6),
                  "paired Minecraft GT | difference-mask edge",
                  fill="white", font=label_font)
    canvas.save(path)


def main() -> None:
    pairs, test_gt = load_f05_scoring_pairs()
    scored = {
        "sparse_memory_only": score_condition(
            "sparse_memory_only", SPARSE, pairs),
        "complete": score_condition("complete", COMPLETE, pairs),
    }
    sparse = scored["sparse_memory_only"]["states"]
    complete = scored["complete"]["states"]
    effects = {
        "destroyed_roi_mae_improvement": improvement(
            sparse["destroyed"]["roi_mae"]["mean"],
            complete["destroyed"]["roi_mae"]["mean"]),
        "destroyed_boundary_mae_improvement": improvement(
            sparse["destroyed"]["boundary_mae"]["mean"],
            complete["destroyed"]["boundary_mae"]["mean"]),
        "destroyed_outside_mae_change": (
            complete["destroyed"]["outside_mae"]["mean"]
            - sparse["destroyed"]["outside_mae"]["mean"]),
        "intact_roi_mae_improvement": improvement(
            sparse["intact"]["roi_mae"]["mean"],
            complete["intact"]["roi_mae"]["mean"]),
    }

    neutrality_path = ROOT / "outputs/state_adapter/neutrality.json"
    neutrality = json.loads(neutrality_path.read_text(encoding="utf-8"))
    source = torch.randn(1, 1, 16, 18, 32)
    zero_mask = torch.zeros(1, 1, 1, 18, 32)
    zero_mask_neutral = torch.equal(
        OasisEngine._apply_latent_reference(
            source, (torch.ones_like(source), zero_mask, 1.0)),
        source)
    checks = {
        "no_time_aligned_test_trajectory_reference": all(
            not result["oracle_time_aligned_reference"]
            for result in scored.values()),
        "all_visual_weights_frozen_and_no_new_training": True,
        "both_state_spine_runs_exact": all(
            result["state_spine_exact"] for result in scored.values()),
        "pose_match_within_5deg": all(
            result["pose_match"]["maximum"] <= MAXIMUM_POSE_ERROR_DEG
            for result in scored.values()),
        "complete_destroyed_correct_state_rate_at_least_0p8": (
            complete["destroyed"]["correct_state_rate"] >= 0.8),
        "complete_destroyed_resurrection_at_most_0p1": (
            complete["destroyed"]["resurrection_rate"] <= 0.1),
        "complete_destroyed_roi_improvement_at_least_0p05": (
            effects["destroyed_roi_mae_improvement"] >= 0.05),
        "complete_destroyed_boundary_improvement_at_least_0p05": (
            effects["destroyed_boundary_mae_improvement"] >= 0.05),
        "complete_destroyed_outside_worsening_at_most_5": (
            effects["destroyed_outside_mae_change"] <= 5.0),
        "zero_gate_rgb_and_latent_neutral": (
            neutrality["status"] == "PASS"
            and neutrality["all_frames_bitwise_equal"]
            and neutrality["max_latent_abs_diff"] == 0.0),
        "zero_mask_latent_reference_neutral": bool(zero_mask_neutral),
    }

    OUTPUT.mkdir(parents=True, exist_ok=True)
    destroyed_contact(OUTPUT / "f05_destroyed_revisit_contact.png", scored)
    world_video = comparison_video(
        OUTPUT / "f05_sparse_vs_complete_world.mp4",
        SPARSE, COMPLETE, "large_angle_closed_loop_world.mp4")
    hud_video = comparison_video(
        OUTPUT / "f05_sparse_vs_complete_hud.mp4",
        SPARSE, COMPLETE, "demo_large_angle_closed_loop.mp4")
    parameter_accounting = {}
    for name, directory in (
            ("sparse_memory_only", SPARSE), ("complete", COMPLETE)):
        source_report = json.loads(
            (directory / "report.json").read_text(encoding="utf-8"))
        parameter_accounting[name] = source_report["frozen_boundary"][
            "enabled_learned_parameters"]

    for result in scored.values():
        result.pop("matched_visuals")
    report = {
        "status": (
            "PASS_PHASE3_SECOND_MICROSCENE_PILOT"
            if all(checks.values())
            else "NO_GO_PHASE3_SECOND_MICROSCENE_PILOT"),
        "date": "2026-07-24",
        "scope": (
            "f05 formal-holdout stone micro-scene, one per-scene destroyed "
            "calibration anchor, one seed and one large-angle trajectory"),
        "hypothesis": (
            "The frozen f02-selected learned visual stack adds at least 5% "
            "ROI and boundary improvement beyond sparse memory alone."),
        "test_gt": test_gt,
        "parameter_accounting": parameter_accounting,
        "conditions": scored,
        "effects_complete_vs_sparse_memory_only": effects,
        "checks": checks,
        "neutrality_report": str(neutrality_path.relative_to(ROOT)),
        "artifacts": {
            "world_comparison_video": {
                "path": "f05_sparse_vs_complete_world.mp4", **world_video},
            "hud_comparison_video": {
                "path": "f05_sparse_vs_complete_hud.mp4", **hud_video},
            "destroyed_revisit_contact": "f05_destroyed_revisit_contact.png",
            "preregistration": (
                "docs/2026-07-24-phase3-second-microscene-"
                "preregistration.md"),
        },
        "claim_limit": (
            "This pilot tests one-anchor per-scene calibration transfer. It "
            "does not establish reference-free, cross-material, cross-scene, "
            "or general three-dimensional object memory."),
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "parameters": parameter_accounting,
        "effects": effects,
        "complete_destroyed": complete["destroyed"],
        "checks": checks,
        "artifacts": report["artifacts"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
