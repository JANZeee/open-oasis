"""Audit frequency-split Train targets with GT structure and OASIS texture."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import audit_visual_coupler_v8_stage5k_patch_texture as stage5k
import run_visual_coupler_v8_stage5a_feasibility as stage5a
import run_visual_coupler_v8_stage5c_decoder_oracle as stage5c
import run_visual_coupler_v8_stage5f_exhaustive_support_oracle as stage5f
import run_visual_coupler_v8_stage5g_context_harmonized_oracle as stage5g
import run_visual_coupler_v8_stage5h_context_texture_oracle as stage5h


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/visual_coupler_v8_stage5o_frequency_split_target_audit"
PROTOCOL = (
    ROOT
    / "research/VISUAL_COUPLER_V8_STAGE5O_FREQUENCY_SPLIT_TARGET_2026-07-29.md"
)
CONTACT = stage5k.CONTACT
PATCH_SIZE = 40
PATCH_STRIDE = 20
GUARD_BAND = 20
GAUSSIAN_KERNEL = (9, 9)
GAUSSIAN_SIGMA = 1.5
COLOUR_SCALE = 25.0
MINIMUM_ROI_IMPROVEMENT = 30.0
MINIMUM_TV_RATIO = 0.75
MAXIMUM_TV_RATIO = 1.50


def lowpass(image: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(
        image.astype(np.float32), GAUSSIAN_KERNEL,
        GAUSSIAN_SIGMA, borderType=cv2.BORDER_REFLECT101)


def residual_tv(residual: np.ndarray) -> float:
    dx = np.abs(residual[:, 1:] - residual[:, :-1]).mean(axis=2).mean()
    dy = np.abs(residual[1:] - residual[:-1]).mean(axis=2).mean()
    return float((dx + dy) / 2.0)


def candidates(
        sparse: np.ndarray, guide_low: np.ndarray, destination_x: int,
        y: int, support_x0: int, support_x1: int) -> list[dict]:
    height, width = sparse.shape[:2]
    if y < 0 or y + PATCH_SIZE > height:
        return []
    guide_patch = guide_low[
        y:y + PATCH_SIZE, destination_x:destination_x + PATCH_SIZE]
    values = []
    for source_x in range(0, width - PATCH_SIZE + 1, PATCH_STRIDE):
        outside_guard = (
            source_x + PATCH_SIZE <= support_x0 - GUARD_BAND
            or source_x >= support_x1 + GUARD_BAND)
        if not outside_guard:
            continue
        patch = sparse[
            y:y + PATCH_SIZE, source_x:source_x + PATCH_SIZE
        ].astype(np.float32)
        patch_low = lowpass(patch)
        residual = patch - patch_low
        guide_residual = (
            guide_patch - lowpass(guide_patch))
        colour_l1 = float(np.abs(patch_low - guide_patch).mean())
        source_residual_tv = residual_tv(residual)
        guide_residual_tv = residual_tv(guide_residual)
        tv_mismatch = abs(
            source_residual_tv - guide_residual_tv
        ) / max(guide_residual_tv, 1.0e-6)
        values.append({
            "x": source_x,
            "colour_l1_lowpass": colour_l1,
            "source_residual_tv": source_residual_tv,
            "guide_residual_tv": guide_residual_tv,
            "tv_mismatch": tv_mismatch,
            "score": colour_l1 / COLOUR_SCALE + tv_mismatch,
            "residual": residual,
        })
    return sorted(values, key=lambda value: (value["score"], value["x"]))


def build_target(
        sparse: np.ndarray, destroyed: np.ndarray,
        regions: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, dict]:
    support = regions["full_support"]
    harmonized, _, harmonization = stage5g.harmonize_target(
        destroyed, sparse, support)
    guide_low = lowpass(harmonized)
    x0, y0, x1, y1 = stage5k.bounding_box(support)
    residual_sum = np.zeros_like(sparse, dtype=np.float32)
    weights = np.zeros(sparse.shape[:2], dtype=np.float32)
    kernel = stage5k.triangular_weight()
    selections = []
    missing_tiles = []
    for y in range(y0, y1 - PATCH_SIZE + 1, PATCH_STRIDE):
        for x in range(x0, x1 - PATCH_SIZE + 1, PATCH_STRIDE):
            available = candidates(sparse, guide_low, x, y, x0, x1)
            if not available:
                missing_tiles.append([x, y])
                continue
            selected = available[0]
            residual_sum[y:y + PATCH_SIZE, x:x + PATCH_SIZE] += (
                selected["residual"] * kernel[:, :, None])
            weights[y:y + PATCH_SIZE, x:x + PATCH_SIZE] += kernel
            selections.append({
                "destination": [x, y],
                "source": [selected["x"], y],
                "score": selected["score"],
                "colour_l1_lowpass": selected["colour_l1_lowpass"],
                "source_residual_tv": selected["source_residual_tv"],
                "guide_residual_tv": selected["guide_residual_tv"],
                "tv_mismatch": selected["tv_mismatch"],
            })
    residual_field = np.zeros_like(sparse, dtype=np.float32)
    covered = weights > 0.0
    residual_field[covered] = residual_sum[covered] / weights[covered, None]
    reconstructed = np.clip(guide_low + residual_field, 0.0, 255.0)
    inverse_roi = (~regions["roi"]).astype(np.uint8)
    distance = cv2.distanceTransform(inverse_roi, cv2.DIST_L2, 5)
    alpha = np.zeros(support.shape, dtype=np.float32)
    alpha[regions["roi"]] = 1.0
    alpha[regions["boundary"]] = np.clip(
        1.0 - distance[regions["boundary"]]
        / float(stage5a.BOUNDARY_RADIUS_PX), 0.0, 1.0)
    target = (
        alpha[:, :, None] * reconstructed
        + (1.0 - alpha[:, :, None]) * sparse.astype(np.float32))
    return np.clip(target, 0.0, 255.0), np.clip(harmonized, 0.0, 255.0), {
        "destination_bbox": [x0, y0, x1, y1],
        "tile_count": len(selections) + len(missing_tiles),
        "selected_tile_count": len(selections),
        "missing_tiles": missing_tiles,
        "maximum_selected_score": max(
            (value["score"] for value in selections), default=float("inf")),
        "mean_selected_score": float(np.mean(
            [value["score"] for value in selections])) if selections else None,
        "harmonization": harmonization,
        "selections": selections,
    }


def write_contact(
        path: Path,
        rows: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]) -> None:
    width, height, header = 640, 360, 44
    canvas = Image.new(
        "RGB", (4 * width, len(rows) * (height + header)), (242, 244, 248))
    try:
        font = ImageFont.truetype(
            "/System/Library/Fonts/Supplemental/Arial.ttf", 17)
    except OSError:
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(canvas)
    labels = (
        "Sparse OASIS", "destroyed Train GT", "harmonized GT structure",
        "frequency-split supervision target")
    for row, (scene_id, sparse, destroyed, harmonized, target) in enumerate(rows):
        y = row * (height + header)
        for column, (label, image) in enumerate(zip(
                labels, (sparse, destroyed, harmonized, target))):
            x = column * width
            canvas.paste(Image.fromarray(image), (x, y + header))
            draw.text(
                (x + 8, y + 12), f"{scene_id} | {label}",
                font=font, fill=(25, 32, 44))
    canvas.save(path)


def main() -> None:
    if not PROTOCOL.is_file():
        raise FileNotFoundError(PROTOCOL)
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise RuntimeError("Stage-5O output must be new or empty")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cache, records, pairs = stage5c.load_train()
    contact = np.asarray(Image.open(CONTACT).convert("RGB"))
    scenes = []
    contact_rows = []
    for scene_index, scene_id in enumerate(stage5a.TRAIN_SCENES):
        pair_id = f"{scene_id}_right_tick288"
        payload = stage5a.payload_for_index(
            cache, records, pairs[pair_id]["destroyed"], torch.device("cpu"))
        regions = stage5f.exhaustive_regions(payload)
        y = scene_index * 404 + 44
        sparse = contact[y:y + 360, 2 * 640:3 * 640].copy()
        destroyed = stage5a.load_rgb(payload["target_path"])
        intact = stage5a.load_rgb(payload["prompt"])
        target_float, harmonized_float, construction = build_target(
            sparse, destroyed, regions)
        target = np.rint(target_float).astype(np.uint8)
        harmonized = np.rint(harmonized_float).astype(np.uint8)
        edit = regions["roi"] | regions["boundary"]
        sparse_roi = stage5a.region_mae(sparse, destroyed, regions["roi"])
        target_roi = stage5a.region_mae(target, destroyed, regions["roi"])
        target_intact = stage5a.region_mae(target, intact, regions["roi"])
        roi_improvement = stage5a.relative_improvement(sparse_roi, target_roi)
        target_tv = stage5h.texture_total_variation(target, edit)
        destroyed_tv = stage5h.texture_total_variation(destroyed, edit)
        tv_ratio = target_tv / max(destroyed_tv, 1.0e-12)
        outside_change = stage5a.region_mae(target, sparse, ~edit)
        checks = {
            "all_tiles_have_source": not construction["missing_tiles"],
            "roi_improvement_at_least_30pct": (
                roi_improvement >= MINIMUM_ROI_IMPROVEMENT),
            "target_closer_to_destroyed_than_intact": target_roi < target_intact,
            "texture_tv_ratio_in_range": (
                MINIMUM_TV_RATIO <= tv_ratio <= MAXIMUM_TV_RATIO),
            "outside_edit_unchanged": outside_change == 0.0,
            "all_values_finite": bool(np.isfinite(target_float).all()),
        }
        passed = all(checks.values())
        scenes.append({
            "scene_id": scene_id,
            "pair_id": pair_id,
            "passed": passed,
            "construction": construction,
            "metrics": {
                "sparse_destroyed_roi_mae": sparse_roi,
                "target_destroyed_roi_mae": target_roi,
                "target_intact_roi_mae": target_intact,
                "roi_improvement_pct": roi_improvement,
                "target_texture_tv": target_tv,
                "destroyed_texture_tv": destroyed_tv,
                "texture_tv_ratio": tv_ratio,
                "outside_edit_mae": outside_change,
            },
            "checks": checks,
        })
        contact_rows.append(
            (scene_id, sparse, destroyed, harmonized, target))
    passed_scene_count = sum(scene["passed"] for scene in scenes)
    wall_pass = all(
        next(scene for scene in scenes if scene["scene_id"] == scene_id)["passed"]
        for scene_id in ("v7_t02", "v7_t03"))
    checks = {
        "at_least_five_of_six_scenes_pass": passed_scene_count >= 5,
        "both_wall_scenes_pass": wall_pass,
    }
    passed = all(checks.values())
    contact_path = OUTPUT / "frequency_split_target_contact.png"
    write_contact(contact_path, contact_rows)
    report = {
        "status": (
            "PASS_V8_STAGE5O_FREQUENCY_SPLIT_TARGET_AUDIT"
            if passed else "NO_GO_V8_STAGE5O_FREQUENCY_SPLIT_TARGET_AUDIT"),
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "configuration": {
            "patch_size": PATCH_SIZE,
            "patch_stride": PATCH_STRIDE,
            "guard_band": GUARD_BAND,
            "gaussian_kernel": GAUSSIAN_KERNEL,
            "gaussian_sigma": GAUSSIAN_SIGMA,
            "colour_scale": COLOUR_SCALE,
            "minimum_roi_improvement_pct": MINIMUM_ROI_IMPROVEMENT,
            "minimum_tv_ratio": MINIMUM_TV_RATIO,
            "maximum_tv_ratio": MAXIMUM_TV_RATIO,
        },
        "passed_scene_count": passed_scene_count,
        "scenes": scenes,
        "checks": checks,
        "sealed_test_accessed": False,
        "gt_usage": (
            "paired Train destroyed RGB supplies harmonized low-frequency supervision; never inference input"),
        "artifacts": {
            "report": str((OUTPUT / "report.json").relative_to(ROOT)),
            "contact": str(contact_path.relative_to(ROOT)),
        },
        "next_action": (
            "run t00/t02/t03 frozen-VAE oracle audit"
            if passed else "stop this target mechanism without retuning"),
        "claim_boundary": (
            "Train-only supervision target audit; no learned/generalization claim"),
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "passed_scene_count": passed_scene_count,
        "wall_pass": wall_pass,
        "scenes": {
            scene["scene_id"]: {
                "passed": scene["passed"],
                **scene["metrics"],
                "missing_tiles": len(scene["construction"]["missing_tiles"]),
            }
            for scene in scenes
        },
        "artifacts": report["artifacts"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
