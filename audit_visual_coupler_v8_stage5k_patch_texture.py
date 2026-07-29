"""Audit local overlapping texture-patch retrieval on six Train scenes."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import run_visual_coupler_v8_stage5a_feasibility as stage5a
import run_visual_coupler_v8_stage5c_decoder_oracle as stage5c
import run_visual_coupler_v8_stage5f_exhaustive_support_oracle as stage5f
import run_visual_coupler_v8_stage5h_context_texture_oracle as stage5h


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/visual_coupler_v8_stage5k_patch_texture_audit"
PROTOCOL = (
    ROOT
    / "research/VISUAL_COUPLER_V8_STAGE5K_PATCH_TEXTURE_RETRIEVAL_2026-07-29.md"
)
CONTACT = (
    ROOT
    / "outputs/visual_coupler_v8_stage5c_decoder_oracle/decoder_aware_oracle_contact.png"
)
PATCH_SIZE = 40
PATCH_STRIDE = 20
GUARD_BAND = 20
OUTLIER_THRESHOLD = 25.0
MAXIMUM_OUTLIER_FRACTION = 0.05
MINIMUM_TV_RATIO = 0.75
MAXIMUM_TV_RATIO = 1.50
TOP_CANDIDATES = 3


def bounding_box(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        raise RuntimeError("empty Stage-5K support")
    return int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)


def patch_tv(patch: np.ndarray) -> float:
    value = patch.astype(np.float32)
    dx = np.abs(value[:, 1:] - value[:, :-1]).mean(axis=2).mean()
    dy = np.abs(value[1:] - value[:-1]).mean(axis=2).mean()
    return float((dx + dy) / 2.0)


def triangular_weight() -> np.ndarray:
    axis = np.minimum(
        np.arange(PATCH_SIZE, dtype=np.float32) + 1.0,
        np.arange(PATCH_SIZE, 0, -1, dtype=np.float32))
    axis /= axis.max()
    return np.maximum(axis[:, None] * axis[None, :], 0.05)


def valid_candidates(
        sparse: np.ndarray, y: int, destination_x0: int,
        destination_x1: int) -> list[dict]:
    height, width = sparse.shape[:2]
    if y < 0 or y + PATCH_SIZE > height:
        return []
    row_median = np.median(
        sparse[y:y + PATCH_SIZE].astype(np.float32), axis=1)
    values = []
    for x in range(0, width - PATCH_SIZE + 1, PATCH_STRIDE):
        outside_guard = (
            x + PATCH_SIZE <= destination_x0 - GUARD_BAND
            or x >= destination_x1 + GUARD_BAND)
        if not outside_guard:
            continue
        patch = sparse[y:y + PATCH_SIZE, x:x + PATCH_SIZE].astype(np.float32)
        deviation = np.abs(patch - row_median[:, None, :]).mean(axis=2)
        outlier_fraction = float((deviation > OUTLIER_THRESHOLD).mean())
        if outlier_fraction > MAXIMUM_OUTLIER_FRACTION:
            continue
        values.append({
            "x": x,
            "outlier_fraction": outlier_fraction,
            "mean_row_deviation": float(deviation.mean()),
            "texture_tv": patch_tv(patch),
            "patch": patch,
        })
    if not values:
        return []
    median_tv = float(np.median([value["texture_tv"] for value in values]))
    for value in values:
        value["score"] = (
            value["mean_row_deviation"] / OUTLIER_THRESHOLD
            + abs(value["texture_tv"] - median_tv) / max(median_tv, 1.0e-6))
    return sorted(values, key=lambda value: (value["score"], value["x"]))


def build_patch_target(
        sparse: np.ndarray, regions: dict[str, np.ndarray]
        ) -> tuple[np.ndarray, dict]:
    support = regions["full_support"]
    x0, y0, x1, y1 = bounding_box(support)
    if (x1 - x0 - PATCH_SIZE) % PATCH_STRIDE != 0:
        raise RuntimeError("support width is incompatible with locked patch grid")
    if (y1 - y0 - PATCH_SIZE) % PATCH_STRIDE != 0:
        raise RuntimeError("support height is incompatible with locked patch grid")
    accumulator = np.zeros_like(sparse, dtype=np.float32)
    weights = np.zeros(sparse.shape[:2], dtype=np.float32)
    kernel = triangular_weight()
    selections = []
    missing_tiles = []
    row_cache: dict[int, list[dict]] = {}
    for row_index, y in enumerate(range(y0, y1 - PATCH_SIZE + 1, PATCH_STRIDE)):
        candidates = valid_candidates(sparse, y, x0, x1)
        row_cache[y] = candidates
        for column_index, x in enumerate(
                range(x0, x1 - PATCH_SIZE + 1, PATCH_STRIDE)):
            if not candidates:
                missing_tiles.append([x, y])
                continue
            choice_index = (row_index + column_index) % min(
                TOP_CANDIDATES, len(candidates))
            selected = candidates[choice_index]
            accumulator[y:y + PATCH_SIZE, x:x + PATCH_SIZE] += (
                selected["patch"] * kernel[:, :, None])
            weights[y:y + PATCH_SIZE, x:x + PATCH_SIZE] += kernel
            selections.append({
                "destination": [x, y],
                "source": [selected["x"], y],
                "rank": choice_index,
                "outlier_fraction": selected["outlier_fraction"],
                "mean_row_deviation": selected["mean_row_deviation"],
                "texture_tv": selected["texture_tv"],
            })
    quilt = sparse.astype(np.float32).copy()
    covered = weights > 0.0
    quilt[covered] = accumulator[covered] / weights[covered, None]

    inverse_roi = (~regions["roi"]).astype(np.uint8)
    distance = cv2.distanceTransform(inverse_roi, cv2.DIST_L2, 5)
    alpha = np.zeros(support.shape, dtype=np.float32)
    alpha[regions["roi"]] = 1.0
    alpha[regions["boundary"]] = np.clip(
        1.0 - distance[regions["boundary"]]
        / float(stage5a.BOUNDARY_RADIUS_PX), 0.0, 1.0)
    target = (
        alpha[:, :, None] * quilt
        + (1.0 - alpha[:, :, None]) * sparse.astype(np.float32))
    return np.clip(target, 0.0, 255.0), {
        "destination_bbox": [x0, y0, x1, y1],
        "tile_count": len(selections) + len(missing_tiles),
        "selected_tile_count": len(selections),
        "missing_tiles": missing_tiles,
        "maximum_selected_outlier_fraction": max(
            (value["outlier_fraction"] for value in selections), default=1.0),
        "minimum_candidates_per_row": min(
            (len(value) for value in row_cache.values()), default=0),
        "maximum_candidates_per_row": max(
            (len(value) for value in row_cache.values()), default=0),
        "selections": selections,
    }


def write_contact(path: Path, rows: list[tuple[str, np.ndarray, np.ndarray]]) -> None:
    width, height, header = 640, 360, 44
    canvas = Image.new(
        "RGB", (2 * width, len(rows) * (height + header)), (242, 244, 248))
    try:
        font = ImageFont.truetype(
            "/System/Library/Fonts/Supplemental/Arial.ttf", 17)
    except OSError:
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(canvas)
    for row, (scene_id, sparse, target) in enumerate(rows):
        y = row * (height + header)
        canvas.paste(Image.fromarray(sparse), (0, y + header))
        canvas.paste(Image.fromarray(target), (width, y + header))
        draw.text((8, y + 12), f"{scene_id} | Sparse OASIS", font=font, fill=(25, 32, 44))
        draw.text((width + 8, y + 12), f"{scene_id} | patch texture target", font=font, fill=(25, 32, 44))
    canvas.save(path)


def main() -> None:
    if not PROTOCOL.is_file():
        raise FileNotFoundError(PROTOCOL)
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise RuntimeError("Stage-5K audit output must be new or empty")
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
        target_float, construction = build_patch_target(sparse, regions)
        target = np.rint(target_float).astype(np.uint8)
        edit = regions["roi"] | regions["boundary"]
        context = stage5a.binary_dilate_square(
            regions["full_support"], stage5a.BOUNDARY_RADIUS_PX
        ) & ~regions["full_support"]
        target_tv = stage5h.texture_total_variation(target, edit)
        context_tv = stage5h.texture_total_variation(sparse, context)
        tv_ratio = target_tv / max(context_tv, 1.0e-12)
        outside = ~edit
        outside_change = stage5a.region_mae(target, sparse, outside)
        checks = {
            "all_tiles_have_source": not construction["missing_tiles"],
            "selected_outlier_at_most_5pct": (
                construction["maximum_selected_outlier_fraction"]
                <= MAXIMUM_OUTLIER_FRACTION),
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
                "target_texture_tv": target_tv,
                "context_texture_tv": context_tv,
                "texture_tv_ratio": tv_ratio,
                "outside_edit_mae": outside_change,
            },
            "checks": checks,
        })
        contact_rows.append((scene_id, sparse, target))
    passed_scene_count = sum(scene["passed"] for scene in scenes)
    checks = {"at_least_five_of_six_scenes_pass": passed_scene_count >= 5}
    passed = all(checks.values())
    contact_path = OUTPUT / "patch_texture_target_contact.png"
    write_contact(contact_path, contact_rows)
    report = {
        "status": (
            "PASS_V8_STAGE5K_PATCH_TEXTURE_AUDIT"
            if passed else "NO_GO_V8_STAGE5K_PATCH_TEXTURE_AUDIT"),
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "configuration": {
            "patch_size": PATCH_SIZE,
            "patch_stride": PATCH_STRIDE,
            "guard_band": GUARD_BAND,
            "outlier_threshold": OUTLIER_THRESHOLD,
            "maximum_outlier_fraction": MAXIMUM_OUTLIER_FRACTION,
            "minimum_tv_ratio": MINIMUM_TV_RATIO,
            "maximum_tv_ratio": MAXIMUM_TV_RATIO,
            "top_candidates": TOP_CANDIDATES,
        },
        "passed_scene_count": passed_scene_count,
        "scenes": scenes,
        "checks": checks,
        "sealed_test_accessed": False,
        "artifacts": {
            "report": str((OUTPUT / "report.json").relative_to(ROOT)),
            "contact": str(contact_path.relative_to(ROOT)),
        },
        "next_action": (
            "run one locked t00 latent oracle with this target"
            if passed else "stop this mechanism without threshold relaxation"),
        "claim_boundary": (
            "Train-only deterministic target audit; no learning or generalisation claim"),
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "passed_scene_count": passed_scene_count,
        "scene_metrics": {
            scene["scene_id"]: {
                "passed": scene["passed"],
                **scene["metrics"],
                "minimum_candidates_per_row": (
                    scene["construction"]["minimum_candidates_per_row"]),
                "maximum_selected_outlier_fraction": (
                    scene["construction"]["maximum_selected_outlier_fraction"]),
            }
            for scene in scenes
        },
        "report": report["artifacts"]["report"],
        "contact": report["artifacts"]["contact"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
