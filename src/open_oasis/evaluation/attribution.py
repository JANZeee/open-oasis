"""Decode-and-score the fixed-f02 component-attribution ablation.

The visual metrics in this file are deliberately labelled reference-conditioned
diagnostics.  Injection references and RGB targets are different tensors but
share the same f02 intact/destroyed source pair, so this is an attribution
study, not an independent visual-generalization evaluation.
"""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from open_oasis.evaluation.closed_loop import load_fixed_scene
from open_oasis.evaluation.large_angle import (
    VIDEO_FPS,
    large_angle_trajectory,
    projected_pixel_reference,
    read_video_rgb,
)
from open_oasis.evaluation.multiseed import evaluate_path, spine_trace
from open_oasis.presentation.video_io import write_video


ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "outputs/visual_coupler_f02_attribution_ablation_20260717"
BASE = ROOT / "outputs/visual_coupler_f02_large_angle_object_transport_pilot"
CONDITION_DIRS = {
    "full": BASE,
    "coupler_only": ROOT / (
        "outputs/visual_coupler_f02_large_angle_object_transport_pilot_"
        "ablation_coupler_only"),
    "transport_only": ROOT / (
        "outputs/visual_coupler_f02_large_angle_object_transport_pilot_"
        "ablation_transport_only"),
    "no_corrector": ROOT / (
        "outputs/visual_coupler_f02_large_angle_object_transport_pilot_"
        "ablation_no_corrector"),
    "no_scope": ROOT / (
        "outputs/visual_coupler_f02_large_angle_object_transport_pilot_"
        "ablation_no_scope"),
}
MANUAL_VISUAL_REVIEW = {
    "full": {
        "status": "PASS_WITH_LIMITATION",
        "finding": (
            "Intact object remains present and destroyed object does not "
            "visibly resurrect; intermediate intact deformation and faint "
            "destroyed-background patches remain."),
    },
    "coupler_only": {
        "status": "NO_GO_VISUAL",
        "finding": (
            "Severe full-frame striping/drift; intact identity is lost on "
            "return. This condition does not close the visual loop."),
    },
    "transport_only": {
        "status": "NO_GO_VISUAL",
        "finding": (
            "Reference-conditioned ROI is strong, but conspicuous brown "
            "block-like objects reappear during destroyed turn frames. The "
            "fixed-scene detector misses this transient structural failure."),
    },
    "no_corrector": {
        "status": "NO_GO_VISUAL",
        "finding": (
            "Dark brown rectangular scars persist through destroyed return "
            "and revisit; the corrector is useful in the fixed-f02 system."),
    },
    "no_scope": {
        "status": "NO_GO_VISUAL",
        "finding": (
            "ROI improves, but pale vertical fragments and structured dark "
            "rectangles are more visible during destroyed return. Scope is "
            "not needed for ROI, but suppresses some structured artifacts."),
    },
}
ENDPOINT = ROOT / (
    "outputs/visual_coupler_f02_large_angle_tombstone_recall_pilot/"
    "large_angle_closed_loop_world.mp4")


def font(size: int):
    path = Path("/System/Library/Fonts/Supplemental/Arial.ttf")
    return (ImageFont.truetype(str(path), size)
            if path.exists() else ImageFont.load_default())


def outside_effect(frames, baseline) -> dict:
    scene = load_fixed_scene()
    values = []
    for frame, reference, (stage, _, transition) in zip(
            frames, baseline, spine_trace()):
        snapshot = transition.snapshot
        state_target = (
            scene.gt_intact if snapshot["target_present"]
            else scene.gt_destroyed)
        mask, _ = projected_pixel_reference(scene, snapshot, state_target)
        if mask is None:
            outside = np.ones(frame.shape[:2], dtype=bool)
        else:
            expanded = cv2.dilate(
                mask.astype(np.uint8), np.ones((31, 31), np.uint8),
                iterations=1).astype(bool)
            outside = ~expanded
        values.append(float(np.abs(
            frame.astype(np.float32) - reference.astype(np.float32)
        )[outside].mean()))
    return {"mean": mean(values), "maximum": max(values), "per_frame": values}


def write_blinded_video(frames_by_condition: dict[str, list[np.ndarray]]):
    names = list(frames_by_condition)
    random.Random(20260717).shuffle(names)
    codes = {chr(ord("A") + index): name for index, name in enumerate(names)}
    reverse = {name: code for code, name in codes.items()}
    stages = [stage for stage, _ in large_angle_trajectory()]
    panel_w, panel_h, bar = 320, 180, 28
    title_font = font(16)
    output_frames = []
    for index, stage in enumerate(stages):
        canvas = Image.new("RGB", (panel_w * 3, (panel_h + bar) * 2),
                           (18, 20, 24))
        draw = ImageDraw.Draw(canvas)
        for tile, name in enumerate(names):
            x = tile % 3 * panel_w
            y = tile // 3 * (panel_h + bar)
            image = Image.fromarray(frames_by_condition[name][index]).resize(
                (panel_w, panel_h))
            canvas.paste(image, (x, y + bar))
            draw.rectangle((x, y, x + panel_w - 1, y + bar - 1),
                           fill=(46, 51, 60))
            draw.text((x + 10, y + 5), f"System {reverse[name]}",
                      fill="white", font=title_font)
        draw.text((panel_w * 2 + 8, panel_h + bar + 8),
                  f"frame {index:02d} | {stage}", fill=(220, 224, 230),
                  font=title_font)
        output_frames.append(np.asarray(canvas, dtype=np.uint8))
    video_path = OUTPUT / "attribution_5way_blinded.mp4"
    video_info = write_video(
        video_path, np.stack(output_frames), fps=VIDEO_FPS)
    (OUTPUT / "blind_mapping.json").write_text(
        json.dumps({
            "warning": "Keep this file away from raters until scoring is locked.",
            "random_seed": 20260717,
            "mapping": codes,
        }, indent=2) + "\n", encoding="utf-8")
    with (OUTPUT / "blind_review_form.csv").open(
            "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "rater_id", "system_code", "intact_return_correct_0_or_1",
            "destroyed_return_correct_0_or_1", "edge_residual_0_to_4",
            "path_flicker_0_to_4", "background_artifact_0_to_4",
            "overall_rank_1_best_to_5_worst", "notes",
        ])
        for code in sorted(codes):
            writer.writerow(["", code, "", "", "", "", "", "", ""])
    return codes, {"path": str(video_path.relative_to(ROOT)), **video_info}


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    baseline = read_video_rgb(ENDPOINT)
    frames_by_condition = {}
    rows = {}
    for name, directory in CONDITION_DIRS.items():
        video = directory / "large_angle_closed_loop_world.mp4"
        report_path = directory / "report.json"
        if not video.is_file() or not report_path.is_file():
            raise FileNotFoundError(f"missing {name}: {video} or {report_path}")
        frames = read_video_rgb(video)
        frames_by_condition[name] = frames
        source = json.loads(report_path.read_text(encoding="utf-8"))
        visual = evaluate_path(frames, True)
        rows[name] = {
            "decoded_h264_visual": {
                key: visual[key] for key in (
                    "intact_object_detection_rate", "center_error_mean_px",
                    "intact_roi_mae_mean", "destroyed_roi_mae_mean",
                    "intact_ab_correct_state_rate",
                    "destroyed_ab_correct_state_rate",
                    "destroyed_resurrection_rate",
                )
            },
            "outside_effect_vs_endpoint_decoded_h264": outside_effect(
                frames, baseline),
            "state_spine": source["state_spine"],
            "source_status": source["status"],
            "ablation": source.get("ablation", {
                "variant": "full",
                "coupler_enabled": True,
                "reference_path_enabled": True,
                "reference_corrector_enabled": True,
                "adaptive_scope_enabled": True,
            }),
            "enabled_learned_parameters": source["frozen_boundary"].get(
                "enabled_learned_parameters", 161251),
            "manual_visual_review": MANUAL_VISUAL_REVIEW[name],
            "source_preencode_diagnostics": {
                "relative_path_mae_reduction": source[
                    "continuous_metrics"]["relative_path_mae_reduction"],
                "outside_path_effect_mean": source[
                    "continuous_metrics"]["outside_path_effect_mean"],
            },
        }

    full = rows["full"]["decoded_h264_visual"]
    for name, row in rows.items():
        current = row["decoded_h264_visual"]
        row["delta_vs_full"] = {
            "intact_roi_mae": (
                current["intact_roi_mae_mean"] - full["intact_roi_mae_mean"]),
            "destroyed_roi_mae": (
                current["destroyed_roi_mae_mean"]
                - full["destroyed_roi_mae_mean"]),
            "outside_effect_mean": (
                row["outside_effect_vs_endpoint_decoded_h264"]["mean"]
                - rows["full"][
                    "outside_effect_vs_endpoint_decoded_h264"]["mean"]),
        }

    mapping, blinded_video = write_blinded_video(frames_by_condition)
    report = {
        "status": "ATTRIBUTION_COMPLETE_INDEPENDENT_VISUAL_EVAL_PENDING",
        "scope": "fixed f02, seed 2026071502, one 83-frame trajectory",
        "metric_input": "uniformly decoded H.264 world frames; HUD excluded",
        "metric_independence": {
            "classification": "reference-conditioned diagnostic",
            "independent_visual_evaluation": False,
            "reason": (
                "injection references and RGB scoring targets are distinct "
                "tensors derived from the same f02 intact/destroyed pair"),
        },
        "conditions": rows,
        "blinded_human_review": {
            "video": blinded_video,
            "form": str((OUTPUT / "blind_review_form.csv").relative_to(ROOT)),
            "mapping_file": str(
                (OUTPUT / "blind_mapping.json").relative_to(ROOT)),
            "mapping_hidden_from_video": True,
            "codes": sorted(mapping),
            "ratings_completed": False,
        },
        "conclusions": [
            "Coupler-only does not close the large-angle loop.",
            "Transport-only retains most reference-conditioned ROI fidelity, so the main endpoint/ROI gain must be attributed to State-Spine-guided latent transport rather than the 160,593-parameter Coupler alone.",
            "Transport-only has transient block-like destroyed-state artifacts missed by the task-coupled detector; the Coupler still contributes to full-path visual suppression/local consistency.",
            "The 433-parameter f02-trained corrector materially improves destroyed reference fidelity in this fixed scene.",
            "The 225-parameter adaptive scope is not necessary for canonical f02 ROI, but manual review indicates that it suppresses some structured edge artifacts while modestly reducing outside effect.",
            "No condition supplies independent visual-generalization evidence.",
        ],
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "conditions": {
            name: {
                **row["decoded_h264_visual"],
                "outside_effect_mean": row[
                    "outside_effect_vs_endpoint_decoded_h264"]["mean"],
                "delta_vs_full": row["delta_vs_full"],
            } for name, row in rows.items()
        },
        "blinded_video": blinded_video,
    }, indent=2))


if __name__ == "__main__":
    main()
