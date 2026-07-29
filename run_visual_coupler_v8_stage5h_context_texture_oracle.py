"""Run the locked same-height OASIS context-texture oracle smoke."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import run_visual_coupler_v8_stage5a_feasibility as stage5a
import run_visual_coupler_v8_stage5c_decoder_oracle as stage5c
import run_visual_coupler_v8_stage5f_exhaustive_support_oracle as stage5f
import run_visual_coupler_v8_stage5g_context_harmonized_oracle as stage5g


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/visual_coupler_v8_stage5h_context_texture_oracle"
PROTOCOL = (
    ROOT
    / "research/VISUAL_COUPLER_V8_STAGE5H_CONTEXT_TEXTURE_ORACLE_2026-07-29.md"
)
PARENT = ROOT / "outputs/visual_coupler_v8_stage5g_context_harmonized_oracle/report.json"
PARENT_VISUAL = (
    ROOT
    / "outputs/visual_coupler_v8_stage5g_context_harmonized_oracle/visual_review.json"
)
PARENT_CONTACT = (
    ROOT
    / "outputs/visual_coupler_v8_stage5g_context_harmonized_oracle/context_harmonized_oracle_contact.png"
)
PAIR_ID = "v7_t00_right_tick288"
SOURCE_OFFSET_X = 280


def bounding_box(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        raise RuntimeError("empty Stage-5H mask")
    return int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)


def build_texture_target(
        sparse: np.ndarray, regions: dict[str, np.ndarray]
        ) -> tuple[np.ndarray, dict]:
    support = regions["full_support"]
    x0, y0, x1, y1 = bounding_box(support)
    source_x0 = x0 + SOURCE_OFFSET_X
    source_x1 = x1 + SOURCE_OFFSET_X
    height, width = support.shape
    source_in_frame = source_x0 >= 0 and source_x1 <= width
    if not source_in_frame:
        raise RuntimeError("Stage-5H source support is out of frame")
    source_mask = np.zeros_like(support)
    source_mask[y0:y1, source_x0:source_x1] = support[y0:y1, x0:x1]
    source_disjoint = not np.any(source_mask & support)
    if not source_disjoint:
        raise RuntimeError("Stage-5H source overlaps destination support")

    shifted = sparse.astype(np.float32).copy()
    shifted[y0:y1, x0:x1] = sparse[y0:y1, source_x0:source_x1]
    inverse_roi = (~regions["roi"]).astype(np.uint8)
    distance = cv2.distanceTransform(inverse_roi, cv2.DIST_L2, 5)
    alpha = np.zeros((height, width), dtype=np.float32)
    alpha[regions["roi"]] = 1.0
    alpha[regions["boundary"]] = np.clip(
        1.0 - distance[regions["boundary"]]
        / float(stage5a.BOUNDARY_RADIUS_PX), 0.0, 1.0)
    target = (
        alpha[:, :, None] * shifted
        + (1.0 - alpha[:, :, None]) * sparse.astype(np.float32))
    return np.clip(target, 0.0, 255.0).astype(np.float32), {
        "destination_bbox": [x0, y0, x1, y1],
        "source_bbox": [source_x0, y0, source_x1, y1],
        "source_offset_x": SOURCE_OFFSET_X,
        "source_in_frame": source_in_frame,
        "source_disjoint": source_disjoint,
        "source_pixels": int(source_mask.sum()),
        "alpha_nonzero_pixels": int((alpha > 0.0).sum()),
        "alpha_mean_inside_roi": float(alpha[regions["roi"]].mean()),
        "alpha_mean_on_boundary": float(alpha[regions["boundary"]].mean()),
    }


def texture_total_variation(image: np.ndarray, mask: np.ndarray) -> float:
    value = image.astype(np.float32)
    dx = np.abs(value[:, 1:] - value[:, :-1]).mean(axis=2)
    dy = np.abs(value[1:] - value[:-1]).mean(axis=2)
    mask_x = mask[:, 1:] & mask[:, :-1]
    mask_y = mask[1:] & mask[:-1]
    return float((dx[mask_x].mean() + dy[mask_y].mean()) / 2.0)


def stage5g_image() -> np.ndarray:
    array = np.asarray(Image.open(PARENT_CONTACT).convert("RGB"))
    return array[44:404, 4 * 640:5 * 640].copy()


def write_contact(
        path: Path, raw_target: np.ndarray, sparse: np.ndarray,
        texture_target: np.ndarray, parent: np.ndarray,
        optimized: np.ndarray) -> None:
    images = (
        ("destroyed Minecraft target", raw_target),
        ("Sparse OASIS input", sparse),
        ("OASIS context-texture target (training only)", texture_target),
        ("Stage-5G color-harmonized oracle", parent),
        ("Stage-5H context-texture oracle", optimized),
    )
    width, height, header = 640, 360, 44
    canvas = Image.new(
        "RGB", (width * len(images), height + header), (242, 244, 248))
    try:
        font = ImageFont.truetype(
            "/System/Library/Fonts/Supplemental/Arial.ttf", 17)
    except OSError:
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(canvas)
    for index, (label, image) in enumerate(images):
        x = index * width
        canvas.paste(Image.fromarray(image), (x, header))
        draw.text((x + 8, 12), label, font=font, fill=(25, 32, 44))
    canvas.save(path)


def main() -> None:
    if not PROTOCOL.is_file():
        raise FileNotFoundError(PROTOCOL)
    parent = stage5a.read_json(PARENT)
    visual = stage5a.read_json(PARENT_VISUAL)
    if parent.get("status") != "PASS_V8_STAGE5G_CONTEXT_HARMONIZED_ORACLE_NUMERIC":
        raise RuntimeError("Stage 5H requires numerical Stage-5G PASS")
    if visual.get("status") != "NO_GO_V8_STAGE5G_VISUAL_REVIEW":
        raise RuntimeError("Stage 5H requires the Stage-5G visual diagnosis")
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise RuntimeError("Stage-5H output must be new or empty")
    OUTPUT.mkdir(parents=True, exist_ok=True)

    cache, records, pairs = stage5c.load_train()
    engine, v7 = stage5c.make_engine()
    v7.requires_grad_(False).eval()
    payload = stage5a.payload_for_index(
        cache, records, pairs[PAIR_ID]["destroyed"], engine.device)
    sparse_latent = stage5a.sparse_rollout(
        engine, payload, stage5a.ORACLE_SEED).detach()
    sparse_rgb = stage5a.decode_rgb(engine, sparse_latent)
    raw_target = stage5a.load_rgb(payload["target_path"])
    intact = stage5a.load_rgb(payload["prompt"])
    regions = stage5f.exhaustive_regions(payload)
    texture_target_float, source_audit = build_texture_target(
        sparse_rgb, regions)
    texture_target = np.rint(texture_target_float).astype(np.uint8)

    started = time.perf_counter()
    result = stage5g.optimize(
        engine, payload, sparse_latent, texture_target_float)
    optimized = result["optimized_rgb"]
    sparse_texture_metrics = stage5f.sample_metrics(
        sparse_rgb, texture_target, sparse_rgb, regions)
    optimized_texture_metrics = stage5f.sample_metrics(
        optimized, texture_target, sparse_rgb, regions)
    texture_effects = stage5f.effects(
        sparse_texture_metrics, optimized_texture_metrics)
    sparse_raw_metrics = stage5f.sample_metrics(
        sparse_rgb, raw_target, sparse_rgb, regions)
    optimized_raw_metrics = stage5f.sample_metrics(
        optimized, raw_target, sparse_rgb, regions)
    raw_effects = stage5f.effects(sparse_raw_metrics, optimized_raw_metrics)
    intact_roi_mae = stage5a.region_mae(
        optimized, intact, regions["roi"])
    edit_region = regions["roi"] | regions["boundary"]
    texture_tv = {
        "target": texture_total_variation(texture_target, edit_region),
        "sparse": texture_total_variation(sparse_rgb, edit_region),
        "stage5g": texture_total_variation(stage5g_image(), edit_region),
        "optimized": texture_total_variation(optimized, edit_region),
    }
    texture_tv["retained_target_fraction"] = (
        texture_tv["optimized"] / max(texture_tv["target"], 1.0e-12))

    checks = {
        "source_in_frame": source_audit["source_in_frame"],
        "source_disjoint": source_audit["source_disjoint"],
        "source_nonempty": source_audit["source_pixels"] > 0,
        "texture_roi_improvement_at_least_50pct": (
            texture_effects["roi_improvement_pct"] >= 50.0),
        "texture_boundary_improvement_at_least_30pct": (
            texture_effects["boundary_improvement_pct"] >= 30.0),
        "texture_full_support_improvement_at_least_30pct": (
            texture_effects["full_support_improvement_pct"] >= 30.0),
        "raw_destroyed_roi_improvement_at_least_10pct": (
            raw_effects["roi_improvement_pct"] >= 10.0),
        "raw_destroyed_roi_closer_than_intact": (
            optimized_raw_metrics["roi_target_mae"] < intact_roi_mae),
        "gap_change_from_sparse_at_most_2": (
            optimized_texture_metrics["gap_change_from_sparse_mae"] <= 2.0),
        "outside_change_from_sparse_at_most_1": (
            optimized_texture_metrics["outside_change_from_sparse_mae"]
            <= 1.0),
        "texture_tv_retains_at_least_75pct": (
            texture_tv["retained_target_fraction"] >= 0.75),
        "texture_tv_at_most_125pct": (
            texture_tv["retained_target_fraction"] <= 1.25),
        "objective_decreased": result["objective_decreased"],
        "positive_first_gradient": result["first_gradient_norm"] > 0.0,
        "all_values_finite": result["all_values_finite"],
        "delta_zero_outside_support": result["maximum_delta_outside"] == 0.0,
        "delta_bounded": result["maximum_delta_inside"] <= stage5c.MAX_DELTA,
        "partition_exhaustive": sum(
            int(regions[name].sum())
            for name in ("roi", "boundary", "gap", "outside")) == 360 * 640,
        "oasis_frozen": not any(
            parameter.requires_grad for parameter in engine.model.parameters()),
        "vae_frozen": not any(
            parameter.requires_grad for parameter in engine.vae.parameters()),
        "v7_frozen": not any(
            parameter.requires_grad for parameter in v7.parameters()),
        "v7_gate_zero": float(v7.gate.detach().cpu()) == 0.0,
    }
    passed = all(checks.values())
    contact = OUTPUT / "context_texture_oracle_contact.png"
    write_contact(
        contact, raw_target, sparse_rgb, texture_target,
        stage5g_image(), optimized)
    report = {
        "status": (
            "PASS_V8_STAGE5H_CONTEXT_TEXTURE_ORACLE_NUMERIC"
            if passed else "NO_GO_V8_STAGE5H_CONTEXT_TEXTURE_ORACLE"),
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "scope": (
            "single Train-only same-height context-texture oracle; "
            "mandatory visual review; no learned module"),
        "configuration": {
            "pair_id": PAIR_ID,
            "seed": stage5a.ORACLE_SEED,
            "source_offset_x": SOURCE_OFFSET_X,
            "boundary_feather_radius_px": stage5a.BOUNDARY_RADIUS_PX,
            "steps": stage5c.FORMAL_STEPS,
            "learning_rate": stage5c.LEARNING_RATE,
            "loss_weights": stage5f.LOSS_WEIGHTS,
        },
        "source_audit": source_audit,
        "metrics": {
            "sparse_to_texture_target": sparse_texture_metrics,
            "optimized_to_texture_target": optimized_texture_metrics,
            "sparse_to_raw_destroyed": sparse_raw_metrics,
            "optimized_to_raw_destroyed": optimized_raw_metrics,
            "optimized_to_intact_roi_mae": intact_roi_mae,
            "texture_total_variation": texture_tv,
        },
        "effects": {
            "texture_target": texture_effects,
            "raw_destroyed": raw_effects,
        },
        "optimization": {
            key: value for key, value in result.items()
            if key != "optimized_rgb"
        },
        "checks": checks,
        "sealed_test_accessed": False,
        "elapsed_seconds": time.perf_counter() - started,
        "artifacts": {
            "report": str((OUTPUT / "report.json").relative_to(ROOT)),
            "contact": str(contact.relative_to(ROOT)),
        },
        "next_action": (
            "perform mandatory visual review before any scaling"
            if passed else "stop; do not scale or retune Stage 5H"),
        "claim_boundary": (
            "single Train oracle with offline current-frame texture target; "
            "not learned, generalized or composited output"),
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "source_audit": source_audit,
        "effects": report["effects"],
        "texture_total_variation": texture_tv,
        "checks": checks,
        "report": report["artifacts"]["report"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
