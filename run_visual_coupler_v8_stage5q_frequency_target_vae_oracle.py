"""Run a locked frozen-VAE oracle for Stage-5O frequency-split targets."""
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


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/visual_coupler_v8_stage5q_frequency_target_vae_oracle"
PROTOCOL = ROOT / "research/VISUAL_COUPLER_V8_STAGE5Q_FREQUENCY_TARGET_VAE_ORACLE_2026-07-29.md"
PARENT = ROOT / "outputs/visual_coupler_v8_stage5p_structure_style_confirmation/report.json"
SCENES = ("v7_t00", "v7_t02", "v7_t03")
TICK = 318
STEPS = 48
MINIMUM_TARGET_ROI_IMPROVEMENT = 25.0
MINIMUM_TARGET_BOUNDARY_IMPROVEMENT = 10.0
MINIMUM_STRUCTURE_IMPROVEMENT = 10.0
MINIMUM_EDGE_IMPROVEMENT = -5.0
MINIMUM_STYLE_RATIO = 0.40
MAXIMUM_STYLE_RATIO = 1.60
MAXIMUM_OUTSIDE_WORSENING = 2.0


def optimize(
        engine, payload: dict, sparse: torch.Tensor,
        target: np.ndarray) -> dict:
    target_tensor = torch.from_numpy(
        target.astype(np.float32) / 255.0
    ).permute(2, 0, 1)[None].to(engine.device)
    with torch.no_grad():
        sparse_tensor = stage5c.decode_tensor(engine, sparse).detach()
    regions = stage5f.exhaustive_regions(payload)
    masks = stage5f.torch_regions(regions, engine.device)
    latent_support = F.interpolate(
        payload["support_mask"].reshape(1, 1, 9, 16),
        size=(18, 32), mode="nearest")[:, :, None]
    raw_delta = torch.nn.Parameter(torch.zeros_like(sparse))
    optimizer = torch.optim.Adam(
        [raw_delta], lr=stage5c.LEARNING_RATE, weight_decay=0.0)
    curve = []
    first_gradient_norm = None
    with torch.no_grad():
        _, initial, _ = stage5f.objective(
            engine, sparse, target_tensor, sparse_tensor,
            latent_support, masks, raw_delta)
    curve.append({"step": 0, **initial})
    for step in range(1, STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        loss, _, _ = stage5f.objective(
            engine, sparse, target_tensor, sparse_tensor,
            latent_support, masks, raw_delta)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite Stage-5Q loss at step {step}")
        loss.backward()
        gradient = raw_delta.grad
        if gradient is None or not torch.isfinite(gradient).all():
            raise RuntimeError(f"invalid Stage-5Q gradient at step {step}")
        gradient_norm = float(gradient.detach().cpu().double().norm())
        if step == 1:
            first_gradient_norm = gradient_norm
        if not math.isfinite(gradient_norm) or gradient_norm <= 0.0:
            raise RuntimeError(f"non-positive Stage-5Q gradient at step {step}")
        optimizer.step()
        with torch.no_grad():
            _, parts, _ = stage5f.objective(
                engine, sparse, target_tensor, sparse_tensor,
                latent_support, masks, raw_delta)
        curve.append({
            "step": step,
            **parts,
            "gradient_norm_before_step": gradient_norm,
        })
    with torch.no_grad():
        delta = stage5c.MAX_DELTA * torch.tanh(raw_delta)
        optimized_latent = sparse + latent_support * delta
        optimized = stage5a.decode_rgb(engine, optimized_latent)
        maximum_inside = float((delta * latent_support).abs().max().cpu())
        maximum_outside = float(
            (delta * (1.0 - latent_support)).abs().max().cpu())
    result = {
        "optimized": optimized,
        "delta": (latent_support * delta).detach().cpu(),
        "curve": curve,
        "initial_objective": curve[0]["objective"],
        "final_objective": curve[-1]["objective"],
        "first_gradient_norm": first_gradient_norm,
        "maximum_delta_inside": maximum_inside,
        "maximum_delta_outside": maximum_outside,
        "objective_decreased": curve[-1]["objective"] < curve[0]["objective"],
        "all_curve_values_finite": all(
            math.isfinite(value)
            for point in curve for value in point.values()
            if isinstance(value, float)),
    }
    del optimizer, raw_delta
    return result


def write_contact(path: Path, rows: list[dict]) -> None:
    width, height, header = 640, 360, 44
    labels = (
        "intact Train RGB", "destroyed Train RGB",
        "Sparse OASIS", "frequency-split target", "frozen-VAE oracle")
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
        images = (
            row["intact"], row["destroyed"], row["sparse"],
            row["target"], row["optimized"])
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
    if parent.get("status") != "PASS_V8_STAGE5P_STRUCTURE_STYLE_CONFIRMATION":
        raise RuntimeError("Stage 5Q requires the corrected Stage-5P PASS")
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise RuntimeError("Stage-5Q output must be new or empty")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cache, records, pairs = stage5c.load_train()
    engine, adapter = stage5c.make_engine()
    started = time.perf_counter()
    rows = []
    contact_rows = []
    deltas = {}

    for scene_id in SCENES:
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
        context_band = stage5p.style_context_band(regions)
        target_float, harmonized_float, construction = stage5o.build_target(
            sparse, destroyed, regions)
        target = np.rint(target_float).astype(np.uint8)
        result = optimize(engine, payload, sparse_latent, target)
        optimized = result["optimized"]
        deltas[pair_id] = result.pop("delta")

        sparse_target_roi = stage5a.region_mae(sparse, target, regions["roi"])
        optimized_target_roi = stage5a.region_mae(
            optimized, target, regions["roi"])
        sparse_target_boundary = stage5a.region_mae(
            sparse, target, regions["boundary"])
        optimized_target_boundary = stage5a.region_mae(
            optimized, target, regions["boundary"])
        target_roi_improvement = stage5a.relative_improvement(
            sparse_target_roi, optimized_target_roi)
        target_boundary_improvement = stage5a.relative_improvement(
            sparse_target_boundary, optimized_target_boundary)

        guide_low = stage5o.lowpass(harmonized_float)
        sparse_low = stage5o.lowpass(sparse)
        optimized_low = stage5o.lowpass(optimized)
        sparse_structure = stage5a.region_mae(sparse_low, guide_low, edit)
        optimized_structure = stage5a.region_mae(
            optimized_low, guide_low, edit)
        structure_improvement = stage5a.relative_improvement(
            sparse_structure, optimized_structure)
        guide_edges = stage5p.gradient_magnitude(guide_low)
        sparse_edges = stage5p.scalar_region_mae(
            stage5p.gradient_magnitude(sparse_low), guide_edges, edit)
        optimized_edges = stage5p.scalar_region_mae(
            stage5p.gradient_magnitude(optimized_low), guide_edges, edit)
        edge_improvement = stage5a.relative_improvement(
            sparse_edges, optimized_edges)

        optimized_destroyed_roi = stage5a.region_mae(
            optimized, destroyed, regions["roi"])
        optimized_intact_roi = stage5a.region_mae(
            optimized, intact, regions["roi"])
        optimized_hf = stage5p.high_frequency_rms(optimized, edit)
        context_hf = stage5p.high_frequency_rms(sparse, context_band)
        high_frequency_ratio = optimized_hf / max(context_hf, 1.0e-12)
        optimized_tv = stage5h.texture_total_variation(optimized, edit)
        context_tv = stage5h.texture_total_variation(sparse, context_band)
        tv_ratio = optimized_tv / max(context_tv, 1.0e-12)
        sparse_outside = stage5a.region_mae(sparse, sparse, regions["outside"])
        optimized_outside = stage5a.region_mae(
            optimized, sparse, regions["outside"])
        outside_worsening = optimized_outside - sparse_outside

        metrics = {
            "sparse_target_roi_mae": sparse_target_roi,
            "optimized_target_roi_mae": optimized_target_roi,
            "target_roi_improvement_pct": target_roi_improvement,
            "sparse_target_boundary_mae": sparse_target_boundary,
            "optimized_target_boundary_mae": optimized_target_boundary,
            "target_boundary_improvement_pct": target_boundary_improvement,
            "sparse_lowpass_structure_mae": sparse_structure,
            "optimized_lowpass_structure_mae": optimized_structure,
            "lowpass_structure_improvement_pct": structure_improvement,
            "sparse_lowpass_edge_mae": sparse_edges,
            "optimized_lowpass_edge_mae": optimized_edges,
            "lowpass_edge_improvement_pct": edge_improvement,
            "optimized_destroyed_roi_mae": optimized_destroyed_roi,
            "optimized_intact_roi_mae": optimized_intact_roi,
            "optimized_high_frequency_rms": optimized_hf,
            "context_high_frequency_rms": context_hf,
            "high_frequency_rms_ratio": high_frequency_ratio,
            "optimized_texture_tv": optimized_tv,
            "context_texture_tv": context_tv,
            "texture_tv_ratio": tv_ratio,
            "outside_worsening_vs_sparse": outside_worsening,
        }
        checks = {
            "objective_decreased": result["objective_decreased"],
            "positive_first_gradient": result["first_gradient_norm"] > 0.0,
            "curve_finite": result["all_curve_values_finite"],
            "delta_bounded": result["maximum_delta_inside"] <= stage5c.MAX_DELTA,
            "delta_zero_outside_support": result["maximum_delta_outside"] == 0.0,
            "target_roi_improvement_at_least_25pct": (
                target_roi_improvement >= MINIMUM_TARGET_ROI_IMPROVEMENT),
            "target_boundary_improvement_at_least_10pct": (
                target_boundary_improvement >= MINIMUM_TARGET_BOUNDARY_IMPROVEMENT),
            "lowpass_structure_improvement_at_least_10pct": (
                structure_improvement >= MINIMUM_STRUCTURE_IMPROVEMENT),
            "lowpass_edge_not_worse_than_5pct": (
                edge_improvement >= MINIMUM_EDGE_IMPROVEMENT),
            "optimized_closer_to_destroyed_than_intact": (
                optimized_destroyed_roi < optimized_intact_roi),
            "high_frequency_rms_ratio_in_range": (
                MINIMUM_STYLE_RATIO <= high_frequency_ratio <= MAXIMUM_STYLE_RATIO),
            "texture_tv_ratio_in_range": (
                MINIMUM_STYLE_RATIO <= tv_ratio <= MAXIMUM_STYLE_RATIO),
            "outside_worsening_at_most_2": (
                outside_worsening <= MAXIMUM_OUTSIDE_WORSENING),
            "all_metrics_finite": all(
                math.isfinite(value) for value in metrics.values()),
        }
        passed = all(checks.values())
        rows.append({
            "scene_id": scene_id,
            "pair_id": pair_id,
            "seed": stage5m.oracle_seed(pair_id),
            "passed": passed,
            "construction": construction,
            "oracle": {
                key: value for key, value in result.items()
                if key != "optimized"
            },
            "metrics": metrics,
            "checks": checks,
        })
        contact_rows.append({
            "scene_id": scene_id,
            "intact": intact,
            "destroyed": destroyed,
            "sparse": sparse,
            "target": target,
            "optimized": optimized,
        })

    torch.save({
        "scope": "Train-only ephemeral Stage-5Q oracle deltas",
        "pair_ids": list(deltas),
        "deltas": deltas,
    }, OUTPUT / "oracle_deltas.pt")
    contact_path = OUTPUT / "frequency_target_vae_oracle_contact.png"
    write_contact(contact_path, contact_rows)
    model_frozen = not any(
        parameter.requires_grad for parameter in engine.model.parameters())
    vae_frozen = not any(
        parameter.requires_grad for parameter in engine.vae.parameters())
    checks = {
        "all_three_scenes_pass": all(row["passed"] for row in rows),
        "oasis_frozen": model_frozen,
        "vae_frozen": vae_frozen,
        "v7_gate_zero": float(adapter.gate.detach().cpu()) == 0.0,
        "test_remained_sealed": True,
    }
    passed = all(checks.values())
    report = {
        "status": (
            "PASS_V8_STAGE5Q_FREQUENCY_TARGET_VAE_ORACLE"
            if passed else "NO_GO_V8_STAGE5Q_FREQUENCY_TARGET_VAE_ORACLE"),
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "parent": str(PARENT.relative_to(ROOT)),
        "scope": "Train-only t00/t02/t03 right tick318; no Dev/Test",
        "configuration": {
            "steps": STEPS,
            "learning_rate": stage5c.LEARNING_RATE,
            "max_delta": stage5c.MAX_DELTA,
            "loss_weights": stage5f.LOSS_WEIGHTS,
            "target_construction": "unchanged Stage-5O frequency split",
        },
        "rows": rows,
        "checks": checks,
        "runtime_seconds": time.perf_counter() - started,
        "trainable_boundaries": {
            "oasis_trainable_parameters": sum(
                parameter.numel() for parameter in engine.model.parameters()
                if parameter.requires_grad),
            "vae_trainable_parameters": sum(
                parameter.numel() for parameter in engine.vae.parameters()
                if parameter.requires_grad),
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
            "build a fixed multi-sample oracle-delta set and train one small local head"
            if passed else
            "stop learned-head work for this target; frozen latent/VAE path is limiting"),
        "claim_boundary": (
            "Train-only per-sample frozen-VAE feasibility; no learned/generalization claim"),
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
