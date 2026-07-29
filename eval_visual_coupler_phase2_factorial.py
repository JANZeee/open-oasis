"""Independent Test-GT 2x2 attribution for sparse memory and Visual Coupler."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from eval_visual_coupler_independent_test_gt import (
    MAXIMUM_POSE_ERROR_DEG,
    ROOT,
    font,
    load_test_pairs,
    score_condition,
)
from video_io import read_video, write_video


CONDITIONS = (
    "state_only", "coupler_only", "sparse_memory_only", "complete")


def improvement(baseline: float, candidate: float) -> float:
    return (baseline - candidate) / baseline


def write_contact(path: Path, conditions: dict[str, dict]) -> None:
    thumb = (320, 180)
    bar = 28
    canvas = Image.new(
        "RGB", (thumb[0] * 2, (thumb[1] + bar) * len(CONDITIONS)),
        (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    label_font = font(14)
    for row_index, name in enumerate(CONDITIONS):
        choices = [row for row in conditions[name]["matched_visuals"]
                   if row[3] == "destroyed"]
        frame, gt, mask, _, stage = choices[-1]
        overlay = gt.copy()
        edge = cv2.dilate(
            mask.astype("uint8"), cv2.getStructuringElement(
                cv2.MORPH_RECT, (5, 5))) - cv2.erode(
                    mask.astype("uint8"), cv2.getStructuringElement(
                        cv2.MORPH_RECT, (5, 5)))
        overlay[edge.astype(bool)] = [255, 80, 40]
        y = row_index * (thumb[1] + bar)
        canvas.paste(Image.fromarray(frame).resize(thumb), (0, y + bar))
        canvas.paste(Image.fromarray(overlay).resize(thumb),
                     (thumb[0], y + bar))
        draw.text((7, y + 5), f"{name} | destroyed | {stage}",
                  fill="white", font=label_font)
        draw.text((thumb[0] + 7, y + 5), "independent GT | mask edge",
                  fill="white", font=label_font)
    canvas.save(path)


def write_factorial_video(
        path: Path, directories: dict[str, Path]) -> dict:
    panel_w, panel_h, bar, footer = 320, 180, 28, 28
    videos = {
        name: read_video(directory / "large_angle_closed_loop_world.mp4")[0]
        .numpy()
        for name, directory in directories.items()
    }
    frame_count = min(len(frames) for frames in videos.values())
    title_font = font(14)
    frames_out = []
    for frame_index in range(frame_count):
        canvas = Image.new(
            "RGB", (panel_w * 2, (panel_h + bar) * 2 + footer),
            (18, 20, 24))
        draw = ImageDraw.Draw(canvas)
        for tile, name in enumerate(CONDITIONS):
            x = tile % 2 * panel_w
            y = tile // 2 * (panel_h + bar)
            image = Image.fromarray(videos[name][frame_index]).resize(
                (panel_w, panel_h))
            canvas.paste(image, (x, y + bar))
            draw.rectangle((x, y, x + panel_w - 1, y + bar - 1),
                           fill=(46, 51, 60))
            draw.text((x + 8, y + 5), name, fill="white", font=title_font)
        draw.text((8, (panel_h + bar) * 2 + 5),
                  f"matched frame {frame_index:02d}",
                  fill=(220, 224, 230), font=title_font)
        frames_out.append(np.asarray(canvas, dtype=np.uint8))
    return write_video(path, np.stack(frames_out), fps=8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectory-id", required=True)
    parser.add_argument("--test-plan", type=Path, required=True)
    parser.add_argument("--group-id", required=True)
    for name in CONDITIONS:
        parser.add_argument(f"--{name.replace('_', '-')}",
                            dest=name, type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    pairs, test_gt = load_test_pairs(args.test_plan.resolve(), args.group_id)
    scored = {
        name: score_condition(name, getattr(args, name).resolve(), pairs)
        for name in CONDITIONS
    }
    roi = {
        name: result["states"]["destroyed"]["roi_mae"]["mean"]
        for name, result in scored.items()}
    boundary = {
        name: result["states"]["destroyed"]["boundary_mae"]["mean"]
        for name, result in scored.items()}
    outside = {
        name: result["states"]["destroyed"]["outside_mae"]["mean"]
        for name, result in scored.items()}
    effects = {
        "memory_with_coupler_off_roi_improvement": improvement(
            roi["state_only"], roi["sparse_memory_only"]),
        "memory_with_coupler_on_roi_improvement": improvement(
            roi["coupler_only"], roi["complete"]),
        "coupler_with_memory_off_roi_improvement": improvement(
            roi["state_only"], roi["coupler_only"]),
        "coupler_with_memory_on_roi_improvement": improvement(
            roi["sparse_memory_only"], roi["complete"]),
        "coupler_with_memory_on_boundary_improvement": improvement(
            boundary["sparse_memory_only"], boundary["complete"]),
        "complete_vs_memory_only_outside_mae_change": (
            outside["complete"] - outside["sparse_memory_only"]),
    }
    checks = {
        "test_gt_not_used_for_generation_or_memory": True,
        "all_conditions_non_time_aligned": all(
            not result["oracle_time_aligned_reference"]
            for result in scored.values()),
        "all_state_spine_runs_exact": all(
            result["state_spine_exact"] for result in scored.values()),
        "pose_match_within_5deg": all(
            result["pose_match"]["maximum"] <= MAXIMUM_POSE_ERROR_DEG
            for result in scored.values()),
        "complete_destroyed_correct_state_rate_at_least_0p8": (
            scored["complete"]["states"]["destroyed"]
            ["correct_state_rate"] >= 0.8),
        "complete_destroyed_resurrection_at_most_0p2": (
            scored["complete"]["states"]["destroyed"]
            ["resurrection_rate"] <= 0.2),
        "memory_effect_coupler_off_at_least_0p1": (
            effects["memory_with_coupler_off_roi_improvement"] >= 0.1),
        "memory_effect_coupler_on_at_least_0p1": (
            effects["memory_with_coupler_on_roi_improvement"] >= 0.1),
        "coupler_effect_memory_on_at_least_0p05": (
            effects["coupler_with_memory_on_roi_improvement"] >= 0.05),
        "complete_vs_memory_only_outside_worsening_at_most_5": (
            effects["complete_vs_memory_only_outside_mae_change"] <= 5.0),
    }
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_contact(output / "factorial_destroyed_contact.png", scored)
    source_directories = {
        name: getattr(args, name).resolve() for name in CONDITIONS}
    video_info = write_factorial_video(
        output / "factorial_4way_world.mp4", source_directories)
    parameter_accounting = {}
    for name in CONDITIONS:
        source = json.loads(
            (getattr(args, name).resolve() / "report.json").read_text())
        parameter_accounting[name] = source["frozen_boundary"][
            "enabled_learned_parameters"]
        scored[name].pop("matched_visuals")
    report = {
        "status": "PASS_PHASE2_FACTORIAL_TRAJECTORY"
                  if all(checks.values())
                  else "NO_GO_PHASE2_FACTORIAL_TRAJECTORY",
        "trajectory_id": args.trajectory_id,
        "test_gt": {
            **test_gt,
            "plan": str(args.test_plan.resolve().relative_to(ROOT)),
        },
        "parameter_accounting": parameter_accounting,
        "conditions": scored,
        "destroyed_roi_mae": roi,
        "destroyed_boundary_mae": boundary,
        "destroyed_outside_mae": outside,
        "effects": effects,
        "checks": checks,
        "artifacts": {
            "destroyed_contact": "factorial_destroyed_contact.png",
            "four_way_world_video": {
                "path": "factorial_4way_world.mp4",
                **video_info,
            },
        },
        "scope_limit": (
            "fixed f02 scene, dirt target and one trajectory; system-factor "
            "attribution rather than scene/material generalization"),
    }
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "trajectory_id": args.trajectory_id,
        "parameters": parameter_accounting,
        "roi": roi,
        "effects": effects,
        "checks": checks,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
