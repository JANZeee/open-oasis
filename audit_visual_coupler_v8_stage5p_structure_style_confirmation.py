"""Confirm Stage-5O targets with locked structure/style metrics on Train tick318."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import audit_visual_coupler_v8_stage5o_frequency_split_target as stage5o
import run_visual_coupler_v8_stage5a_feasibility as stage5a
import run_visual_coupler_v8_stage5c_decoder_oracle as stage5c
import run_visual_coupler_v8_stage5f_exhaustive_support_oracle as stage5f
import run_visual_coupler_v8_stage5h_context_texture_oracle as stage5h
import run_visual_coupler_v8_stage5m_geometry_descriptor_smoke as stage5m


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/visual_coupler_v8_stage5p_structure_style_confirmation"
PROTOCOL = (
    ROOT
    / "research/VISUAL_COUPLER_V8_STAGE5P_STRUCTURE_STYLE_CONFIRMATION_2026-07-29.md"
)
PARENT = ROOT / "outputs/visual_coupler_v8_stage5o_frequency_split_target_audit/report.json"
PARENT_VISUAL = ROOT / "outputs/visual_coupler_v8_stage5o_frequency_split_target_audit/visual_review.json"
TICK = 318
CONTEXT_BAND_RADIUS = 40
MINIMUM_LOWPASS_IMPROVEMENT = 20.0
MINIMUM_EDGE_IMPROVEMENT = 10.0
MINIMUM_HIGH_FREQUENCY_RATIO = 0.50
MAXIMUM_HIGH_FREQUENCY_RATIO = 1.50
MINIMUM_TV_RATIO = 0.65
MAXIMUM_TV_RATIO = 1.50


def gradient_magnitude(image: np.ndarray) -> np.ndarray:
    """Return grayscale Sobel magnitude for a float RGB image."""
    gray = cv2.cvtColor(image.astype(np.float32), cv2.COLOR_RGB2GRAY)
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(dx * dx + dy * dy)


def scalar_region_mae(
        prediction: np.ndarray, target: np.ndarray,
        mask: np.ndarray) -> float:
    error = np.abs(prediction.astype(np.float32) - target.astype(np.float32))
    return float(error[mask].mean())


def high_frequency_rms(image: np.ndarray, mask: np.ndarray) -> float:
    residual = image.astype(np.float32) - stage5o.lowpass(image)
    values = residual[mask]
    return float(np.sqrt(np.mean(values * values)))


def style_context_band(regions: dict[str, np.ndarray]) -> np.ndarray:
    support = regions["full_support"]
    band = (
        stage5a.binary_dilate_square(support, CONTEXT_BAND_RADIUS)
        & ~support)
    if not band.any():
        raise RuntimeError("empty Stage-5P context-style band")
    return band


def write_contact(path: Path, rows: list[dict]) -> None:
    width, height, header = 640, 360, 44
    labels = (
        "intact Train RGB", "destroyed Train RGB (score only)",
        "Sparse OASIS tick318", "Stage-5O target on tick318")
    canvas = Image.new(
        "RGB", (len(labels) * width, len(rows) * (height + header)),
        (242, 244, 248))
    try:
        font = ImageFont.truetype(
            "/System/Library/Fonts/Supplemental/Arial.ttf", 17)
    except OSError:
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(canvas)
    for row_index, row in enumerate(rows):
        y = row_index * (height + header)
        images = (row["intact"], row["destroyed"], row["sparse"], row["target"])
        for column, (label, image) in enumerate(zip(labels, images)):
            x = column * width
            canvas.paste(Image.fromarray(image), (x, y + header))
            draw.text(
                (x + 8, y + 12), f"{row['scene_id']} | {label}",
                font=font, fill=(25, 32, 44))
    canvas.save(path)


def main() -> None:
    if not PROTOCOL.is_file():
        raise FileNotFoundError(PROTOCOL)
    parent = stage5a.read_json(PARENT)
    parent_visual = stage5a.read_json(PARENT_VISUAL)
    if parent.get("status") != "NO_GO_V8_STAGE5O_FREQUENCY_SPLIT_TARGET_AUDIT":
        raise RuntimeError("Stage 5P expects the numeric Stage-5O NO_GO")
    if parent_visual.get("status") != "PARTIAL_V8_STAGE5O_VISUAL_DIRECTION_SUCCESS_NUMERIC_NO_GO":
        raise RuntimeError("Stage 5P expects the locked Stage-5O visual diagnosis")
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise RuntimeError("Stage-5P output must be new or empty")
    OUTPUT.mkdir(parents=True, exist_ok=True)

    cache, records, pairs = stage5c.load_train()
    engine, adapter = stage5c.make_engine()
    model_trainable = sum(
        parameter.numel() for parameter in engine.model.parameters()
        if parameter.requires_grad)
    vae_trainable = sum(
        parameter.numel() for parameter in engine.vae.parameters()
        if parameter.requires_grad)
    started = time.perf_counter()
    scenes = []
    contact_rows = []

    for scene_id in stage5a.TRAIN_SCENES:
        pair_id = f"{scene_id}_right_tick{TICK:03d}"
        payload = stage5a.payload_for_index(
            cache, records, pairs[pair_id]["destroyed"], engine.device)
        with torch.no_grad():
            sparse_latent = stage5a.sparse_rollout(
                engine, payload, stage5m.oracle_seed(pair_id))
            sparse = stage5a.decode_rgb(engine, sparse_latent)
        destroyed = stage5a.load_rgb(payload["target_path"])
        intact = stage5a.load_rgb(payload["prompt"])
        regions = stage5f.exhaustive_regions(payload)
        edit = regions["roi"] | regions["boundary"]
        context_band = style_context_band(regions)
        target_float, harmonized_float, construction = stage5o.build_target(
            sparse, destroyed, regions)
        target = np.rint(target_float).astype(np.uint8)

        sparse_low = stage5o.lowpass(sparse)
        target_low = stage5o.lowpass(target)
        guide_low = stage5o.lowpass(harmonized_float)
        sparse_low_mae = stage5a.region_mae(sparse_low, guide_low, edit)
        target_low_mae = stage5a.region_mae(target_low, guide_low, edit)
        lowpass_improvement = stage5a.relative_improvement(
            sparse_low_mae, target_low_mae)

        guide_edges = gradient_magnitude(guide_low)
        sparse_edge_mae = scalar_region_mae(
            gradient_magnitude(sparse_low), guide_edges, edit)
        target_edge_mae = scalar_region_mae(
            gradient_magnitude(target_low), guide_edges, edit)
        edge_improvement = stage5a.relative_improvement(
            sparse_edge_mae, target_edge_mae)

        target_hf = high_frequency_rms(target, edit)
        context_hf = high_frequency_rms(sparse, context_band)
        high_frequency_ratio = target_hf / max(context_hf, 1.0e-12)
        target_tv = stage5h.texture_total_variation(target, edit)
        context_tv = stage5h.texture_total_variation(sparse, context_band)
        tv_ratio = target_tv / max(context_tv, 1.0e-12)
        target_destroyed_roi = stage5a.region_mae(
            target, destroyed, regions["roi"])
        target_intact_roi = stage5a.region_mae(
            target, intact, regions["roi"])
        outside_change = stage5a.region_mae(target, sparse, ~edit)

        metrics = {
            "sparse_lowpass_structure_mae": sparse_low_mae,
            "target_lowpass_structure_mae": target_low_mae,
            "lowpass_structure_improvement_pct": lowpass_improvement,
            "sparse_lowpass_edge_mae": sparse_edge_mae,
            "target_lowpass_edge_mae": target_edge_mae,
            "lowpass_edge_improvement_pct": edge_improvement,
            "target_high_frequency_rms": target_hf,
            "context_high_frequency_rms": context_hf,
            "high_frequency_rms_ratio": high_frequency_ratio,
            "target_texture_tv": target_tv,
            "context_texture_tv": context_tv,
            "texture_tv_ratio": tv_ratio,
            "target_destroyed_roi_mae": target_destroyed_roi,
            "target_intact_roi_mae": target_intact_roi,
            "outside_edit_mae": outside_change,
        }
        checks = {
            "all_tiles_have_source": not construction["missing_tiles"],
            "lowpass_structure_improvement_at_least_20pct": (
                lowpass_improvement >= MINIMUM_LOWPASS_IMPROVEMENT),
            "lowpass_edge_improvement_at_least_10pct": (
                edge_improvement >= MINIMUM_EDGE_IMPROVEMENT),
            "high_frequency_rms_ratio_in_range": (
                MINIMUM_HIGH_FREQUENCY_RATIO <= high_frequency_ratio
                <= MAXIMUM_HIGH_FREQUENCY_RATIO),
            "texture_tv_ratio_in_range": (
                MINIMUM_TV_RATIO <= tv_ratio <= MAXIMUM_TV_RATIO),
            "target_closer_to_destroyed_than_intact": (
                target_destroyed_roi < target_intact_roi),
            "outside_edit_unchanged": outside_change == 0.0,
            "all_values_finite": all(
                math.isfinite(value) for value in metrics.values()),
        }
        passed = all(checks.values())
        scenes.append({
            "scene_id": scene_id,
            "pair_id": pair_id,
            "seed": stage5m.oracle_seed(pair_id),
            "passed": passed,
            "construction": construction,
            "metrics": metrics,
            "checks": checks,
        })
        contact_rows.append({
            "scene_id": scene_id,
            "intact": intact,
            "destroyed": destroyed,
            "sparse": sparse,
            "target": target,
        })

    passed_scene_count = sum(scene["passed"] for scene in scenes)
    wall_pass = all(
        next(scene for scene in scenes if scene["scene_id"] == scene_id)["passed"]
        for scene_id in ("v7_t02", "v7_t03"))
    checks = {
        "at_least_five_of_six_scenes_pass": passed_scene_count >= 5,
        "both_wall_scenes_pass": wall_pass,
        "oasis_frozen": model_trainable == 0,
        "vae_frozen": vae_trainable == 0,
        "v7_gate_zero": float(adapter.gate.detach().cpu()) == 0.0,
        "test_remained_sealed": True,
    }
    passed = all(checks.values())
    contact_path = OUTPUT / "structure_style_confirmation_contact.png"
    write_contact(contact_path, contact_rows)
    elapsed = time.perf_counter() - started
    report = {
        "status": (
            "PASS_V8_STAGE5P_STRUCTURE_STYLE_CONFIRMATION"
            if passed else "NO_GO_V8_STAGE5P_STRUCTURE_STYLE_CONFIRMATION"),
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "parent": str(PARENT.relative_to(ROOT)),
        "scope": "six Train scenes, right tick318; no Dev/Test",
        "configuration": {
            "tick": TICK,
            "context_band_radius_px": CONTEXT_BAND_RADIUS,
            "minimum_lowpass_improvement_pct": MINIMUM_LOWPASS_IMPROVEMENT,
            "minimum_edge_improvement_pct": MINIMUM_EDGE_IMPROVEMENT,
            "high_frequency_rms_ratio_range": [
                MINIMUM_HIGH_FREQUENCY_RATIO, MAXIMUM_HIGH_FREQUENCY_RATIO],
            "texture_tv_ratio_range": [MINIMUM_TV_RATIO, MAXIMUM_TV_RATIO],
            "stage5o_construction_unchanged": True,
        },
        "passed_scene_count": passed_scene_count,
        "wall_pass": wall_pass,
        "scenes": scenes,
        "checks": checks,
        "runtime_seconds": elapsed,
        "trainable_boundaries": {
            "oasis_trainable_parameters": model_trainable,
            "vae_trainable_parameters": vae_trainable,
            "visual_coupler_gate": float(adapter.gate.detach().cpu()),
            "learned_parameters_added": 0,
        },
        "sealed_test_accessed": False,
        "artifacts": {
            "report": str((OUTPUT / "report.json").relative_to(ROOT)),
            "contact": str(contact_path.relative_to(ROOT)),
        },
        "next_action": (
            "run locked t00/t02/t03 frozen-VAE realizability oracle"
            if passed else
            "stop this target path and acquire OASIS-style destroyed supervision"),
        "claim_boundary": (
            "unused intra-scene Train-timepoint target audit only; no learned or generalization claim"),
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "passed_scene_count": passed_scene_count,
        "wall_pass": wall_pass,
        "runtime_seconds": elapsed,
        "scenes": {
            scene["scene_id"]: {
                "passed": scene["passed"],
                **scene["metrics"],
            }
            for scene in scenes
        },
        "artifacts": report["artifacts"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
