"""Run the locked context-harmonized Stage-5G decoder-aware oracle smoke."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.nn import functional as F

import run_visual_coupler_v8_stage5a_feasibility as stage5a
import run_visual_coupler_v8_stage5c_decoder_oracle as stage5c
import run_visual_coupler_v8_stage5f_exhaustive_support_oracle as stage5f


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/visual_coupler_v8_stage5g_context_harmonized_oracle"
PROTOCOL = (
    ROOT
    / "research/VISUAL_COUPLER_V8_STAGE5G_CONTEXT_HARMONIZED_ORACLE_2026-07-29.md"
)
PARENT = ROOT / "outputs/visual_coupler_v8_stage5f_exhaustive_support_smoke/report.json"
PARENT_CONTACT = (
    ROOT
    / "outputs/visual_coupler_v8_stage5f_exhaustive_support_smoke/exhaustive_support_smoke_contact.png"
)
PAIR_ID = "v7_t00_right_tick288"
CALIBRATION_RADIUS = 40
SLOPE_RANGE = (0.8, 1.2)
OFFSET_RANGE = (-32.0, 32.0)


def harmonize_target(
        target: np.ndarray, sparse: np.ndarray,
        support: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    band = stage5a.binary_dilate_square(
        support, CALIBRATION_RADIUS) & ~support
    if not band.any():
        raise RuntimeError("empty Stage-5G calibration band")
    source = target.astype(np.float64)
    destination = sparse.astype(np.float64)
    calibrated = source.copy()
    parameters = []
    for channel in range(3):
        x = source[:, :, channel][band]
        y = destination[:, :, channel][band]
        design = np.stack([x, np.ones_like(x)], axis=1)
        slope, offset = np.linalg.lstsq(design, y, rcond=None)[0]
        slope = float(np.clip(slope, *SLOPE_RANGE))
        offset = float(np.clip(offset, *OFFSET_RANGE))
        calibrated[:, :, channel] = slope * source[:, :, channel] + offset
        parameters.append({"slope": slope, "offset": offset})
    calibrated = np.clip(calibrated, 0.0, 255.0).astype(np.float32)
    raw_band_mae = stage5a.region_mae(target, sparse, band)
    calibrated_uint8 = np.rint(calibrated).astype(np.uint8)
    calibrated_band_mae = stage5a.region_mae(calibrated_uint8, sparse, band)
    return calibrated, band, {
        "parameters": parameters,
        "band_pixels": int(band.sum()),
        "raw_target_to_sparse_mae": raw_band_mae,
        "calibrated_target_to_sparse_mae": calibrated_band_mae,
        "mae_reduction_pct": stage5a.relative_improvement(
            raw_band_mae, calibrated_band_mae),
    }


def optimize(
        engine, payload: dict, sparse: torch.Tensor,
        calibrated_target: np.ndarray) -> dict:
    target_rgb = torch.from_numpy(
        calibrated_target / 255.0
    ).permute(2, 0, 1)[None].to(engine.device)
    with torch.no_grad():
        sparse_rgb_tensor = stage5c.decode_tensor(engine, sparse).detach()
    regions = stage5f.exhaustive_regions(payload)
    masks = stage5f.torch_regions(regions, engine.device)
    latent_support = F.interpolate(
        payload["support_mask"].reshape(1, 1, 9, 16),
        size=(18, 32), mode="nearest")[:, :, None]
    raw_delta = torch.nn.Parameter(torch.zeros_like(sparse))
    optimizer = torch.optim.Adam(
        [raw_delta], lr=stage5c.LEARNING_RATE, weight_decay=0.0)
    curve = []
    with torch.no_grad():
        _, initial, _ = stage5f.objective(
            engine, sparse, target_rgb, sparse_rgb_tensor,
            latent_support, masks, raw_delta)
    curve.append({"step": 0, **initial})
    first_gradient_norm = None
    for step in range(1, stage5c.FORMAL_STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        loss, _, _ = stage5f.objective(
            engine, sparse, target_rgb, sparse_rgb_tensor,
            latent_support, masks, raw_delta)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite Stage-5G loss at step {step}")
        loss.backward()
        gradient = raw_delta.grad
        if gradient is None or not torch.isfinite(gradient).all():
            raise RuntimeError(f"invalid Stage-5G gradient at step {step}")
        gradient_norm = float(gradient.detach().cpu().double().norm())
        if step == 1:
            first_gradient_norm = gradient_norm
        if not math.isfinite(gradient_norm) or gradient_norm <= 0.0:
            raise RuntimeError(f"non-positive Stage-5G gradient at step {step}")
        optimizer.step()
        with torch.no_grad():
            _, parts, _ = stage5f.objective(
                engine, sparse, target_rgb, sparse_rgb_tensor,
                latent_support, masks, raw_delta)
        curve.append({
            "step": step,
            **parts,
            "gradient_norm_before_step": gradient_norm,
        })
    with torch.no_grad():
        delta = stage5c.MAX_DELTA * torch.tanh(raw_delta)
        optimized = sparse + latent_support * delta
        optimized_rgb = stage5a.decode_rgb(engine, optimized)
        maximum_inside = float((delta * latent_support).abs().max().cpu())
        maximum_outside = float(
            (delta * (1.0 - latent_support)).abs().max().cpu())
    return {
        "optimized_rgb": optimized_rgb,
        "curve": curve,
        "initial_objective": curve[0]["objective"],
        "final_objective": curve[-1]["objective"],
        "first_gradient_norm": first_gradient_norm,
        "objective_decreased": curve[-1]["objective"] < curve[0]["objective"],
        "all_values_finite": all(
            math.isfinite(value)
            for row in curve for value in row.values()
            if isinstance(value, float)),
        "maximum_delta_inside": maximum_inside,
        "maximum_delta_outside": maximum_outside,
    }


def stage5f_image() -> np.ndarray:
    array = np.asarray(Image.open(PARENT_CONTACT).convert("RGB"))
    return array[44:404, 3 * 640:4 * 640].copy()


def write_contact(
        path: Path, raw_target: np.ndarray, calibrated_target: np.ndarray,
        sparse: np.ndarray, parent: np.ndarray, optimized: np.ndarray) -> None:
    rows = (
        ("destroyed Minecraft target", raw_target),
        ("context-harmonized target (training only)", calibrated_target),
        ("Sparse OASIS input", sparse),
        ("Stage-5F raw-target oracle", parent),
        ("Stage-5G harmonized oracle", optimized),
    )
    width, height, header = 640, 360, 44
    canvas = Image.new(
        "RGB", (width * len(rows), height + header), (242, 244, 248))
    try:
        font = ImageFont.truetype(
            "/System/Library/Fonts/Supplemental/Arial.ttf", 17)
    except OSError:
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(canvas)
    for index, (label, image) in enumerate(rows):
        x = index * width
        canvas.paste(Image.fromarray(image), (x, header))
        draw.text((x + 8, 12), label, font=font, fill=(25, 32, 44))
    canvas.save(path)


def main() -> None:
    if not PROTOCOL.is_file():
        raise FileNotFoundError(PROTOCOL)
    parent = stage5a.read_json(PARENT)
    if parent.get("status") != "PASS_V8_STAGE5F_EXHAUSTIVE_SUPPORT_SMOKE":
        raise RuntimeError("Stage 5G requires accepted numerical Stage-5F smoke")
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise RuntimeError("Stage-5G output must be new or empty")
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
    support = regions["full_support"]
    calibrated_float, calibration_band, calibration = harmonize_target(
        raw_target, sparse_rgb, support)
    calibrated_uint8 = np.rint(calibrated_float).astype(np.uint8)

    started = time.perf_counter()
    result = optimize(engine, payload, sparse_latent, calibrated_float)
    optimized = result["optimized_rgb"]
    sparse_calibrated_metrics = stage5f.sample_metrics(
        sparse_rgb, calibrated_uint8, sparse_rgb, regions)
    optimized_calibrated_metrics = stage5f.sample_metrics(
        optimized, calibrated_uint8, sparse_rgb, regions)
    sparse_raw_metrics = stage5f.sample_metrics(
        sparse_rgb, raw_target, sparse_rgb, regions)
    optimized_raw_metrics = stage5f.sample_metrics(
        optimized, raw_target, sparse_rgb, regions)
    calibrated_effects = stage5f.effects(
        sparse_calibrated_metrics, optimized_calibrated_metrics)
    raw_effects = stage5f.effects(sparse_raw_metrics, optimized_raw_metrics)
    optimized_intact_roi_mae = stage5a.region_mae(
        optimized, intact, regions["roi"])
    destroyed_closer_than_intact = (
        optimized_raw_metrics["roi_target_mae"] < optimized_intact_roi_mae)

    checks = {
        "calibration_band_mae_reduction_at_least_20pct": (
            calibration["mae_reduction_pct"] >= 20.0),
        "calibrated_roi_improvement_at_least_50pct": (
            calibrated_effects["roi_improvement_pct"] >= 50.0),
        "calibrated_boundary_improvement_at_least_30pct": (
            calibrated_effects["boundary_improvement_pct"] >= 30.0),
        "calibrated_full_support_improvement_at_least_30pct": (
            calibrated_effects["full_support_improvement_pct"] >= 30.0),
        "raw_destroyed_roi_improvement_at_least_20pct": (
            raw_effects["roi_improvement_pct"] >= 20.0),
        "raw_destroyed_roi_closer_than_intact": destroyed_closer_than_intact,
        "gap_change_from_sparse_at_most_2": (
            optimized_calibrated_metrics["gap_change_from_sparse_mae"] <= 2.0),
        "outside_change_from_sparse_at_most_1": (
            optimized_calibrated_metrics["outside_change_from_sparse_mae"]
            <= 1.0),
        "raw_gap_target_worsening_at_most_1": (
            raw_effects["gap_target_worsening"] <= 1.0),
        "objective_decreased": result["objective_decreased"],
        "positive_first_gradient": result["first_gradient_norm"] > 0.0,
        "all_values_finite": result["all_values_finite"],
        "delta_zero_outside_support": result["maximum_delta_outside"] == 0.0,
        "delta_bounded": result["maximum_delta_inside"] <= stage5c.MAX_DELTA,
        "partition_exhaustive": sum(
            int(regions[name].sum())
            for name in ("roi", "boundary", "gap", "outside")) == 360 * 640,
        "calibration_band_outside_support": not np.any(
            calibration_band & support),
        "oasis_frozen": not any(
            parameter.requires_grad for parameter in engine.model.parameters()),
        "vae_frozen": not any(
            parameter.requires_grad for parameter in engine.vae.parameters()),
        "v7_frozen": not any(
            parameter.requires_grad for parameter in v7.parameters()),
        "v7_gate_zero": float(v7.gate.detach().cpu()) == 0.0,
    }
    passed = all(checks.values())
    contact = OUTPUT / "context_harmonized_oracle_contact.png"
    write_contact(
        contact, raw_target, calibrated_uint8, sparse_rgb,
        stage5f_image(), optimized)
    report = {
        "status": (
            "PASS_V8_STAGE5G_CONTEXT_HARMONIZED_ORACLE_NUMERIC"
            if passed else "NO_GO_V8_STAGE5G_CONTEXT_HARMONIZED_ORACLE"),
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "scope": (
            "single Train-only context-harmonized per-sample oracle; "
            "visual review required; no learned module"),
        "configuration": {
            "pair_id": PAIR_ID,
            "seed": stage5a.ORACLE_SEED,
            "calibration_radius_px": CALIBRATION_RADIUS,
            "slope_range": SLOPE_RANGE,
            "offset_range": OFFSET_RANGE,
            "steps": stage5c.FORMAL_STEPS,
            "learning_rate": stage5c.LEARNING_RATE,
            "loss_weights": stage5f.LOSS_WEIGHTS,
        },
        "calibration": calibration,
        "metrics": {
            "sparse_to_calibrated_target": sparse_calibrated_metrics,
            "optimized_to_calibrated_target": optimized_calibrated_metrics,
            "sparse_to_raw_target": sparse_raw_metrics,
            "optimized_to_raw_target": optimized_raw_metrics,
            "optimized_to_intact_roi_mae": optimized_intact_roi_mae,
        },
        "effects": {
            "calibrated_target": calibrated_effects,
            "raw_target": raw_effects,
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
            "perform mandatory visual review before any formal scaling"
            if passed else "stop; do not scale or retune Stage 5G"),
        "claim_boundary": (
            "single Train oracle with offline context calibration; not a "
            "learned Visual Coupler, generalization or deployment result"),
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "calibration": calibration,
        "effects": report["effects"],
        "checks": checks,
        "report": report["artifacts"]["report"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
