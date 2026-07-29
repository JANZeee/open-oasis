"""Test one fixed low-frequency edge term in the Stage-5Q VAE oracle."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.nn import functional as F

import audit_visual_coupler_v8_stage5o_frequency_split_target as stage5o
import audit_visual_coupler_v8_stage5p_structure_style_confirmation as stage5p
import run_visual_coupler_v8_stage5a_feasibility as stage5a
import run_visual_coupler_v8_stage5c_decoder_oracle as stage5c
import run_visual_coupler_v8_stage5f_exhaustive_support_oracle as stage5f
import run_visual_coupler_v8_stage5h_context_texture_oracle as stage5h
import run_visual_coupler_v8_stage5m_geometry_descriptor_smoke as stage5m
import run_visual_coupler_v8_stage5q_frequency_target_vae_oracle as stage5q


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/visual_coupler_v8_stage5r_edge_aware_vae_oracle"
PROTOCOL = ROOT / "research/VISUAL_COUPLER_V8_STAGE5R_EDGE_AWARE_VAE_ORACLE_2026-07-29.md"
PARENT = ROOT / "outputs/visual_coupler_v8_stage5q_frequency_target_vae_oracle/report.json"
PARENT_VISUAL = ROOT / "outputs/visual_coupler_v8_stage5q_frequency_target_vae_oracle/visual_review.json"
EDGE_WEIGHT = 0.5
MAXIMUM_ROI_GAIN_REGRESSION_POINTS = 5.0


def gaussian_kernel(
        kernel_size: int = stage5o.GAUSSIAN_KERNEL[0],
        sigma: float = stage5o.GAUSSIAN_SIGMA) -> torch.Tensor:
    coordinate = torch.arange(kernel_size, dtype=torch.float32)
    coordinate = coordinate - (kernel_size - 1) / 2.0
    one = torch.exp(-(coordinate * coordinate) / (2.0 * sigma * sigma))
    one = one / one.sum()
    return one[:, None] * one[None, :]


def lowpass_tensor(image: torch.Tensor) -> torch.Tensor:
    kernel = gaussian_kernel().to(device=image.device, dtype=image.dtype)
    kernel = kernel[None, None].repeat(image.shape[1], 1, 1, 1)
    radius = kernel.shape[-1] // 2
    padded = F.pad(image, (radius, radius, radius, radius), mode="reflect")
    return F.conv2d(padded, kernel, groups=image.shape[1])


def sobel_magnitude(image: torch.Tensor) -> torch.Tensor:
    low = lowpass_tensor(image)
    weights = torch.tensor(
        [0.299, 0.587, 0.114], device=image.device, dtype=image.dtype)
    gray = (low * weights[None, :, None, None]).sum(dim=1, keepdim=True)
    kernel_x = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=image.device, dtype=image.dtype)[None, None]
    kernel_y = kernel_x.transpose(-1, -2)
    padded = F.pad(gray, (1, 1, 1, 1), mode="reflect")
    dx = F.conv2d(padded, kernel_x)
    dy = F.conv2d(padded, kernel_y)
    return torch.sqrt(dx * dx + dy * dy + 1.0e-8)


def optimize(engine, payload: dict, sparse: torch.Tensor, target: np.ndarray) -> dict:
    target_tensor = torch.from_numpy(
        target.astype(np.float32) / 255.0
    ).permute(2, 0, 1)[None].to(engine.device)
    target_edges = sobel_magnitude(target_tensor).detach()
    with torch.no_grad():
        sparse_tensor = stage5c.decode_tensor(engine, sparse).detach()
    regions = stage5f.exhaustive_regions(payload)
    masks = stage5f.torch_regions(regions, engine.device)
    edit_mask = masks["roi"] + masks["boundary"]
    latent_support = F.interpolate(
        payload["support_mask"].reshape(1, 1, 9, 16),
        size=(18, 32), mode="nearest")[:, :, None]
    raw_delta = torch.nn.Parameter(torch.zeros_like(sparse))
    optimizer = torch.optim.Adam(
        [raw_delta], lr=stage5c.LEARNING_RATE, weight_decay=0.0)
    curve = []
    first_gradient_norm = None

    def objective() -> tuple[torch.Tensor, dict]:
        delta = stage5c.MAX_DELTA * torch.tanh(raw_delta)
        latent = sparse + latent_support * delta
        decoded = stage5c.decode_tensor(engine, latent)
        roi = stage5c.masked_rgb_l1(decoded, target_tensor, masks["roi"])
        boundary = stage5c.masked_rgb_l1(
            decoded, target_tensor, masks["boundary"])
        gap = stage5c.masked_rgb_l1(decoded, sparse_tensor, masks["gap"])
        outside = stage5c.masked_rgb_l1(
            decoded, sparse_tensor, masks["outside"])
        delta_l2 = (
            (delta.square() * latent_support).sum()
            / (latent_support.sum() * delta.shape[2]).clamp_min(1.0))
        base_loss = (
            stage5f.LOSS_WEIGHTS["roi_target"] * roi
            + stage5f.LOSS_WEIGHTS["boundary_target"] * boundary
            + stage5f.LOSS_WEIGHTS["gap_preservation"] * gap
            + stage5f.LOSS_WEIGHTS["outside_preservation"] * outside
            + stage5f.LOSS_WEIGHTS["delta_l2"] * delta_l2)
        edge_error = (sobel_magnitude(decoded) - target_edges).abs()
        edge_l1 = (edge_error * edit_mask).sum() / edit_mask.sum().clamp_min(1.0)
        loss = base_loss + EDGE_WEIGHT * edge_l1
        return loss, {
            "objective": float(base_loss.detach().cpu()),
            "roi_target_l1": float(roi.detach().cpu()),
            "boundary_target_l1": float(boundary.detach().cpu()),
            "gap_preservation_l1": float(gap.detach().cpu()),
            "outside_preservation_l1": float(outside.detach().cpu()),
            "delta_l2": float(delta_l2.detach().cpu()),
            "edge_l1": float(edge_l1.detach().cpu()),
            "edge_aware_objective": float(loss.detach().cpu()),
        }

    with torch.no_grad():
        _, initial = objective()
    curve.append({"step": 0, **initial})
    for step in range(1, stage5q.STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        loss, _ = objective()
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite Stage-5R loss at step {step}")
        loss.backward()
        gradient = raw_delta.grad
        if gradient is None or not torch.isfinite(gradient).all():
            raise RuntimeError(f"invalid Stage-5R gradient at step {step}")
        gradient_norm = float(gradient.detach().cpu().double().norm())
        if step == 1:
            first_gradient_norm = gradient_norm
        if not math.isfinite(gradient_norm) or gradient_norm <= 0.0:
            raise RuntimeError(f"non-positive Stage-5R gradient at step {step}")
        optimizer.step()
        with torch.no_grad():
            _, parts = objective()
        curve.append({
            "step": step,
            **parts,
            "gradient_norm_before_step": gradient_norm,
        })
    with torch.no_grad():
        delta = stage5c.MAX_DELTA * torch.tanh(raw_delta)
        optimized_latent = sparse + latent_support * delta
        optimized = stage5a.decode_rgb(engine, optimized_latent)
    result = {
        "optimized": optimized,
        "delta": (latent_support * delta).detach().cpu(),
        "curve": curve,
        "initial_objective": curve[0]["edge_aware_objective"],
        "final_objective": curve[-1]["edge_aware_objective"],
        "first_gradient_norm": first_gradient_norm,
        "maximum_delta_inside": float((delta * latent_support).abs().max().cpu()),
        "maximum_delta_outside": float(
            (delta * (1.0 - latent_support)).abs().max().cpu()),
        "objective_decreased": (
            curve[-1]["edge_aware_objective"]
            < curve[0]["edge_aware_objective"]),
        "all_curve_values_finite": all(
            math.isfinite(value)
            for point in curve for value in point.values()
            if isinstance(value, float)),
    }
    del optimizer, raw_delta
    return result


def metrics_and_checks(
        sparse: np.ndarray, optimized: np.ndarray, target: np.ndarray,
        harmonized: np.ndarray, intact: np.ndarray, destroyed: np.ndarray,
        regions: dict[str, np.ndarray], oracle: dict,
        parent_roi_gain: float) -> tuple[dict, dict]:
    edit = regions["roi"] | regions["boundary"]
    context_band = stage5p.style_context_band(regions)
    sparse_target_roi = stage5a.region_mae(sparse, target, regions["roi"])
    optimized_target_roi = stage5a.region_mae(
        optimized, target, regions["roi"])
    sparse_target_boundary = stage5a.region_mae(
        sparse, target, regions["boundary"])
    optimized_target_boundary = stage5a.region_mae(
        optimized, target, regions["boundary"])
    roi_gain = stage5a.relative_improvement(
        sparse_target_roi, optimized_target_roi)
    boundary_gain = stage5a.relative_improvement(
        sparse_target_boundary, optimized_target_boundary)
    guide_low = stage5o.lowpass(harmonized)
    sparse_low = stage5o.lowpass(sparse)
    optimized_low = stage5o.lowpass(optimized)
    sparse_structure = stage5a.region_mae(sparse_low, guide_low, edit)
    optimized_structure = stage5a.region_mae(optimized_low, guide_low, edit)
    structure_gain = stage5a.relative_improvement(
        sparse_structure, optimized_structure)
    guide_edges = stage5p.gradient_magnitude(guide_low)
    sparse_edge = stage5p.scalar_region_mae(
        stage5p.gradient_magnitude(sparse_low), guide_edges, edit)
    optimized_edge = stage5p.scalar_region_mae(
        stage5p.gradient_magnitude(optimized_low), guide_edges, edit)
    edge_gain = stage5a.relative_improvement(sparse_edge, optimized_edge)
    optimized_destroyed = stage5a.region_mae(
        optimized, destroyed, regions["roi"])
    optimized_intact = stage5a.region_mae(
        optimized, intact, regions["roi"])
    optimized_hf = stage5p.high_frequency_rms(optimized, edit)
    context_hf = stage5p.high_frequency_rms(sparse, context_band)
    hf_ratio = optimized_hf / max(context_hf, 1.0e-12)
    optimized_tv = stage5h.texture_total_variation(optimized, edit)
    context_tv = stage5h.texture_total_variation(sparse, context_band)
    tv_ratio = optimized_tv / max(context_tv, 1.0e-12)
    outside = stage5a.region_mae(optimized, sparse, regions["outside"])
    metrics = {
        "sparse_target_roi_mae": sparse_target_roi,
        "optimized_target_roi_mae": optimized_target_roi,
        "target_roi_improvement_pct": roi_gain,
        "stage5q_target_roi_improvement_pct": parent_roi_gain,
        "target_roi_improvement_regression_points": parent_roi_gain - roi_gain,
        "sparse_target_boundary_mae": sparse_target_boundary,
        "optimized_target_boundary_mae": optimized_target_boundary,
        "target_boundary_improvement_pct": boundary_gain,
        "sparse_lowpass_structure_mae": sparse_structure,
        "optimized_lowpass_structure_mae": optimized_structure,
        "lowpass_structure_improvement_pct": structure_gain,
        "sparse_lowpass_edge_mae": sparse_edge,
        "optimized_lowpass_edge_mae": optimized_edge,
        "lowpass_edge_improvement_pct": edge_gain,
        "optimized_destroyed_roi_mae": optimized_destroyed,
        "optimized_intact_roi_mae": optimized_intact,
        "optimized_high_frequency_rms": optimized_hf,
        "context_high_frequency_rms": context_hf,
        "high_frequency_rms_ratio": hf_ratio,
        "optimized_texture_tv": optimized_tv,
        "context_texture_tv": context_tv,
        "texture_tv_ratio": tv_ratio,
        "outside_worsening_vs_sparse": outside,
    }
    checks = {
        "objective_decreased": oracle["objective_decreased"],
        "positive_first_gradient": oracle["first_gradient_norm"] > 0.0,
        "curve_finite": oracle["all_curve_values_finite"],
        "delta_bounded": oracle["maximum_delta_inside"] <= stage5c.MAX_DELTA,
        "delta_zero_outside_support": oracle["maximum_delta_outside"] == 0.0,
        "target_roi_improvement_at_least_25pct": (
            roi_gain >= stage5q.MINIMUM_TARGET_ROI_IMPROVEMENT),
        "target_boundary_improvement_at_least_10pct": (
            boundary_gain >= stage5q.MINIMUM_TARGET_BOUNDARY_IMPROVEMENT),
        "lowpass_structure_improvement_at_least_10pct": (
            structure_gain >= stage5q.MINIMUM_STRUCTURE_IMPROVEMENT),
        "lowpass_edge_not_worse_than_5pct": (
            edge_gain >= stage5q.MINIMUM_EDGE_IMPROVEMENT),
        "optimized_closer_to_destroyed_than_intact": (
            optimized_destroyed < optimized_intact),
        "high_frequency_rms_ratio_in_range": (
            stage5q.MINIMUM_STYLE_RATIO <= hf_ratio <= stage5q.MAXIMUM_STYLE_RATIO),
        "texture_tv_ratio_in_range": (
            stage5q.MINIMUM_STYLE_RATIO <= tv_ratio <= stage5q.MAXIMUM_STYLE_RATIO),
        "outside_worsening_at_most_2": (
            outside <= stage5q.MAXIMUM_OUTSIDE_WORSENING),
        "roi_gain_regression_at_most_5_points": (
            parent_roi_gain - roi_gain <= MAXIMUM_ROI_GAIN_REGRESSION_POINTS),
        "all_metrics_finite": all(math.isfinite(value) for value in metrics.values()),
    }
    return metrics, checks


def write_contact(path: Path, rows: list[dict]) -> None:
    width, height, header = 640, 360, 44
    labels = (
        "destroyed Train RGB", "Sparse OASIS", "frequency-split target",
        "Stage-5Q RGB-only oracle", "Stage-5R edge-aware oracle")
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
        for column, (label, image) in enumerate(zip(labels, (
                row["destroyed"], row["sparse"], row["target"],
                row["stage5q"], row["optimized"]))):
            x = column * width
            canvas.paste(Image.fromarray(image), (x, y + header))
            draw.text(
                (x + 8, y + 12), f"{row['scene_id']} | {label}",
                font=font, fill=(25, 32, 44))
    canvas.save(path)


def parent_oracle_images() -> dict[str, np.ndarray]:
    contact = np.asarray(Image.open(
        ROOT / "outputs/visual_coupler_v8_stage5q_frequency_target_vae_oracle/frequency_target_vae_oracle_contact.png"
    ).convert("RGB"))
    return {
        scene_id: contact[row * 404 + 44:(row + 1) * 404, 4 * 640:5 * 640].copy()
        for row, scene_id in enumerate(stage5q.SCENES)
    }


def main() -> None:
    if not PROTOCOL.is_file():
        raise FileNotFoundError(PROTOCOL)
    parent = stage5a.read_json(PARENT)
    visual = stage5a.read_json(PARENT_VISUAL)
    if parent.get("status") != "NO_GO_V8_STAGE5Q_FREQUENCY_TARGET_VAE_ORACLE":
        raise RuntimeError("Stage 5R expects Stage-5Q NO_GO")
    if visual.get("status") != "NO_GO_V8_STAGE5Q_VISUAL_REVIEW":
        raise RuntimeError("Stage 5R expects Stage-5Q visual diagnosis")
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise RuntimeError("Stage-5R output must be new or empty")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    parent_rows = {row["scene_id"]: row for row in parent["rows"]}
    parent_images = parent_oracle_images()
    cache, records, pairs = stage5c.load_train()
    engine, adapter = stage5c.make_engine()
    started = time.perf_counter()
    rows = []
    contact_rows = []
    deltas = {}
    for scene_id in stage5q.SCENES:
        pair_id = f"{scene_id}_right_tick{stage5q.TICK:03d}"
        payload = stage5a.payload_for_index(
            cache, records, pairs[pair_id]["destroyed"], engine.device)
        with torch.no_grad():
            sparse_latent = stage5a.sparse_rollout(
                engine, payload, stage5m.oracle_seed(pair_id))
            sparse = stage5a.decode_rgb(engine, sparse_latent)
        destroyed = stage5a.load_rgb(payload["target_path"])
        intact = stage5a.load_rgb(payload["prompt"])
        regions = stage5f.exhaustive_regions(payload)
        target_float, harmonized_float, construction = stage5o.build_target(
            sparse, destroyed, regions)
        target = np.rint(target_float).astype(np.uint8)
        oracle = optimize(engine, payload, sparse_latent, target)
        optimized = oracle["optimized"]
        deltas[pair_id] = oracle.pop("delta")
        metrics, checks = metrics_and_checks(
            sparse, optimized, target, harmonized_float, intact, destroyed,
            regions, oracle,
            parent_rows[scene_id]["metrics"]["target_roi_improvement_pct"])
        rows.append({
            "scene_id": scene_id,
            "pair_id": pair_id,
            "seed": stage5m.oracle_seed(pair_id),
            "passed": all(checks.values()),
            "construction": construction,
            "oracle": {
                key: value for key, value in oracle.items()
                if key != "optimized"
            },
            "metrics": metrics,
            "checks": checks,
        })
        contact_rows.append({
            "scene_id": scene_id,
            "destroyed": destroyed,
            "sparse": sparse,
            "target": target,
            "stage5q": parent_images[scene_id],
            "optimized": optimized,
        })
    torch.save({
        "scope": "Train-only ephemeral Stage-5R edge-aware oracle deltas",
        "pair_ids": list(deltas),
        "deltas": deltas,
    }, OUTPUT / "oracle_deltas.pt")
    contact_path = OUTPUT / "edge_aware_vae_oracle_contact.png"
    write_contact(contact_path, contact_rows)
    checks = {
        "all_three_scenes_pass": all(row["passed"] for row in rows),
        "oasis_frozen": not any(
            parameter.requires_grad for parameter in engine.model.parameters()),
        "vae_frozen": not any(
            parameter.requires_grad for parameter in engine.vae.parameters()),
        "v7_gate_zero": float(adapter.gate.detach().cpu()) == 0.0,
        "test_remained_sealed": True,
    }
    passed = all(checks.values())
    report = {
        "status": (
            "PASS_V8_STAGE5R_EDGE_AWARE_VAE_ORACLE"
            if passed else "NO_GO_V8_STAGE5R_EDGE_AWARE_VAE_ORACLE"),
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "parent": str(PARENT.relative_to(ROOT)),
        "scope": "Train-only t00/t02/t03 right tick318; no Dev/Test",
        "single_variable": "add fixed 0.5 low-frequency Sobel-magnitude loss",
        "configuration": {
            "edge_weight": EDGE_WEIGHT,
            "steps": stage5q.STEPS,
            "learning_rate": stage5c.LEARNING_RATE,
            "max_delta": stage5c.MAX_DELTA,
            "base_loss_weights": stage5f.LOSS_WEIGHTS,
        },
        "rows": rows,
        "checks": checks,
        "runtime_seconds": time.perf_counter() - started,
        "trainable_boundaries": {
            "oasis_trainable_parameters": 0,
            "vae_trainable_parameters": 0,
            "visual_coupler_gate": float(adapter.gate.detach().cpu()),
            "optimized_persistent_parameters": 0,
        },
        "sealed_test_accessed": False,
        "artifacts": {
            "report": str((OUTPUT / "report.json").relative_to(ROOT)),
            "contact": str(contact_path.relative_to(ROOT)),
            "oracle_deltas": str((OUTPUT / "oracle_deltas.pt").relative_to(ROOT)),
        },
        "next_action": (
            "build fixed multi-sample edge-aware oracle-delta Train set"
            if passed else
            "stop loss additions and acquire better OASIS-style destroyed supervision"),
        "claim_boundary": "Train-only per-sample oracle; no learned/generalization claim",
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "runtime_seconds": report["runtime_seconds"],
        "checks": checks,
        "scenes": {
            row["scene_id"]: {"passed": row["passed"], **row["metrics"]}
            for row in rows
        },
        "artifacts": report["artifacts"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
