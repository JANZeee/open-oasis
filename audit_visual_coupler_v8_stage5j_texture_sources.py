"""Audit deterministic same-height OASIS texture retrieval on six Train scenes."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

import run_visual_coupler_v8_stage5a_feasibility as stage5a
import run_visual_coupler_v8_stage5c_decoder_oracle as stage5c
import run_visual_coupler_v8_stage5f_exhaustive_support_oracle as stage5f
import run_visual_coupler_v8_stage5h_context_texture_oracle as stage5h


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/visual_coupler_v8_stage5j_texture_source_audit"
PROTOCOL = (
    ROOT
    / "research/VISUAL_COUPLER_V8_STAGE5J_AUTOMATIC_TEXTURE_RETRIEVAL_2026-07-29.md"
)
CONTACT = (
    ROOT
    / "outputs/visual_coupler_v8_stage5c_decoder_oracle/decoder_aware_oracle_contact.png"
)
CANDIDATE_OFFSETS = tuple(range(-320, 321, 20))
OUTLIER_THRESHOLD = 25.0
MAXIMUM_OUTLIER_FRACTION = 0.05
MINIMUM_TV_RATIO = 0.75
MAXIMUM_TV_RATIO = 1.50


def shift_mask(mask: np.ndarray, offset: int) -> np.ndarray | None:
    height, width = mask.shape
    shifted = np.zeros_like(mask)
    if offset > 0:
        if offset >= width or np.any(mask[:, width - offset:]):
            return None
        shifted[:, offset:] = mask[:, :width - offset]
    elif offset < 0:
        amount = -offset
        if amount >= width or np.any(mask[:, :amount]):
            return None
        shifted[:, :width - amount] = mask[:, amount:]
    else:
        return None
    return shifted


def shifted_image(image: np.ndarray, offset: int) -> np.ndarray:
    shifted = image.astype(np.float32).copy()
    if offset > 0:
        shifted[:, :-offset] = image[:, offset:]
    else:
        amount = -offset
        shifted[:, amount:] = image[:, :-amount]
    return shifted


def texture_target(
        sparse: np.ndarray, regions: dict[str, np.ndarray], offset: int
        ) -> np.ndarray:
    source = shifted_image(sparse, offset)
    inverse_roi = (~regions["roi"]).astype(np.uint8)
    distance = cv2.distanceTransform(inverse_roi, cv2.DIST_L2, 5)
    alpha = np.zeros(regions["roi"].shape, dtype=np.float32)
    alpha[regions["roi"]] = 1.0
    alpha[regions["boundary"]] = np.clip(
        1.0 - distance[regions["boundary"]]
        / float(stage5a.BOUNDARY_RADIUS_PX), 0.0, 1.0)
    return np.clip(
        alpha[:, :, None] * source
        + (1.0 - alpha[:, :, None]) * sparse.astype(np.float32),
        0.0, 255.0).astype(np.float32)


def evaluate_candidate(
        sparse: np.ndarray, regions: dict[str, np.ndarray],
        offset: int) -> dict | None:
    support = regions["full_support"]
    source_support = shift_mask(support, offset)
    source_roi = shift_mask(regions["roi"], offset)
    if source_support is None or source_roi is None:
        return None
    if np.any(source_support & support):
        return None
    row_median = np.median(sparse.astype(np.float32), axis=1)
    deviation = np.abs(
        sparse.astype(np.float32) - row_median[:, None, :]).mean(axis=2)
    outlier_fraction = float(
        (deviation[source_support] > OUTLIER_THRESHOLD).mean())
    context_band = stage5a.binary_dilate_square(
        support, stage5a.BOUNDARY_RADIUS_PX) & ~support
    source_tv = stage5h.texture_total_variation(sparse, source_roi)
    context_tv = stage5h.texture_total_variation(sparse, context_band)
    tv_ratio = source_tv / max(context_tv, 1.0e-12)
    target = texture_target(sparse, regions, offset)
    target_uint8 = np.rint(target).astype(np.uint8)
    boundary_mae = stage5a.region_mae(
        target_uint8, sparse, regions["boundary"])
    valid = (
        outlier_fraction <= MAXIMUM_OUTLIER_FRACTION
        and MINIMUM_TV_RATIO <= tv_ratio <= MAXIMUM_TV_RATIO)
    return {
        "offset": offset,
        "outlier_fraction": outlier_fraction,
        "source_roi_tv": source_tv,
        "context_band_tv": context_tv,
        "tv_ratio": tv_ratio,
        "boundary_source_mae": boundary_mae,
        "valid": valid,
    }


def main() -> None:
    if not PROTOCOL.is_file():
        raise FileNotFoundError(PROTOCOL)
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise RuntimeError("Stage-5J audit output must be new or empty")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cache, records, pairs = stage5c.load_train()
    contact = np.asarray(Image.open(CONTACT).convert("RGB"))
    scenes = []
    for scene_index, scene_id in enumerate(stage5a.TRAIN_SCENES):
        pair_id = f"{scene_id}_right_tick288"
        payload = stage5a.payload_for_index(
            cache, records, pairs[pair_id]["destroyed"], torch.device("cpu"))
        regions = stage5f.exhaustive_regions(payload)
        y = scene_index * 404 + 44
        sparse = contact[y:y + 360, 2 * 640:3 * 640].copy()
        candidates = []
        for offset in CANDIDATE_OFFSETS:
            candidate = evaluate_candidate(sparse, regions, offset)
            if candidate is not None:
                candidates.append(candidate)
        valid = [candidate for candidate in candidates if candidate["valid"]]
        selected = min(
            valid,
            key=lambda value: (
                value["boundary_source_mae"],
                abs(value["offset"]), value["offset"]),
            default=None)
        fixed = next(
            (candidate for candidate in candidates
             if candidate["offset"] == stage5h.SOURCE_OFFSET_X),
            None)
        scenes.append({
            "scene_id": scene_id,
            "pair_id": pair_id,
            "candidate_count": len(candidates),
            "valid_candidate_count": len(valid),
            "selected": selected,
            "fixed_plus_280": fixed,
            "candidates": candidates,
        })
    valid_scene_count = sum(scene["selected"] is not None for scene in scenes)
    t00 = next(scene for scene in scenes if scene["scene_id"] == "v7_t00")
    t00_selected = t00["selected"]
    t00_fixed = t00["fixed_plus_280"]
    checks = {
        "at_least_five_scenes_have_valid_source": valid_scene_count >= 5,
        "t00_selected_source_exists": t00_selected is not None,
        "t00_selected_source_valid": (
            t00_selected is not None and t00_selected["valid"]),
        "t00_selected_no_worse_than_fixed_plus_280": (
            t00_selected is not None and t00_fixed is not None
            and t00_selected["boundary_source_mae"]
            <= t00_fixed["boundary_source_mae"]),
    }
    passed = all(checks.values())
    report = {
        "status": (
            "PASS_V8_STAGE5J_TEXTURE_SOURCE_AUDIT"
            if passed else "NO_GO_V8_STAGE5J_TEXTURE_SOURCE_AUDIT"),
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "configuration": {
            "candidate_offsets": CANDIDATE_OFFSETS,
            "outlier_threshold": OUTLIER_THRESHOLD,
            "maximum_outlier_fraction": MAXIMUM_OUTLIER_FRACTION,
            "minimum_tv_ratio": MINIMUM_TV_RATIO,
            "maximum_tv_ratio": MAXIMUM_TV_RATIO,
        },
        "valid_scene_count": valid_scene_count,
        "scenes": scenes,
        "checks": checks,
        "sealed_test_accessed": False,
        "next_action": (
            "run one t00 oracle using the automatically selected source"
            if passed else "do not run automatic-source oracle"),
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "valid_scene_count": valid_scene_count,
        "selected_offsets": {
            scene["scene_id"]: (
                None if scene["selected"] is None
                else scene["selected"]["offset"])
            for scene in scenes
        },
        "t00_selected": t00_selected,
        "t00_fixed_plus_280": t00_fixed,
        "checks": checks,
        "report": str((OUTPUT / "report.json").relative_to(ROOT)),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
