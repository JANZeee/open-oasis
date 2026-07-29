"""Run the locked two-stage ring-local boundary compensation oracle."""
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
import run_visual_coupler_v8_stage5h_context_texture_oracle as stage5h


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/visual_coupler_v8_stage5i_ring_boundary_compensation"
PROTOCOL = (
    ROOT
    / "research/VISUAL_COUPLER_V8_STAGE5I_RING_BOUNDARY_COMPENSATION_2026-07-29.md"
)
PARENT = ROOT / "outputs/visual_coupler_v8_stage5h_context_texture_oracle/report.json"
PARENT_VISUAL = ROOT / "outputs/visual_coupler_v8_stage5h_context_texture_oracle/visual_review.json"
PAIR_ID = "v7_t00_right_tick288"
SEAM_MAX_DELTA = 1.0
SEAM_STEPS = 48
SEAM_LEARNING_RATE = 0.05


def first_stage(
        engine, payload: dict, sparse: torch.Tensor,
        texture_target: np.ndarray) -> dict:
    target_rgb = torch.from_numpy(
        texture_target / 255.0
    ).permute(2, 0, 1)[None].to(engine.device)
    with torch.no_grad():
        sparse_rgb_tensor = stage5c.decode_tensor(engine, sparse).detach()
    regions = stage5f.exhaustive_regions(payload)
    masks = stage5f.torch_regions(regions, engine.device)
    support = F.interpolate(
        payload["support_mask"].reshape(1, 1, 9, 16),
        size=(18, 32), mode="nearest")[:, :, None]
    raw_delta = torch.nn.Parameter(torch.zeros_like(sparse))
    optimizer = torch.optim.Adam(
        [raw_delta], lr=stage5c.LEARNING_RATE, weight_decay=0.0)
    curve = []
    with torch.no_grad():
        _, initial, _ = stage5f.objective(
            engine, sparse, target_rgb, sparse_rgb_tensor,
            support, masks, raw_delta)
    curve.append({"step": 0, **initial})
    first_gradient_norm = None
    for step in range(1, stage5c.FORMAL_STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        loss, _, _ = stage5f.objective(
            engine, sparse, target_rgb, sparse_rgb_tensor,
            support, masks, raw_delta)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite first-stage loss at {step}")
        loss.backward()
        gradient = raw_delta.grad
        if gradient is None or not torch.isfinite(gradient).all():
            raise RuntimeError(f"invalid first-stage gradient at {step}")
        gradient_norm = float(gradient.detach().cpu().double().norm())
        if step == 1:
            first_gradient_norm = gradient_norm
        if not math.isfinite(gradient_norm) or gradient_norm <= 0.0:
            raise RuntimeError(f"non-positive first-stage gradient at {step}")
        optimizer.step()
        with torch.no_grad():
            _, parts, _ = stage5f.objective(
                engine, sparse, target_rgb, sparse_rgb_tensor,
                support, masks, raw_delta)
        curve.append({"step": step, **parts})
    with torch.no_grad():
        delta = stage5c.MAX_DELTA * torch.tanh(raw_delta)
        latent = (sparse + support * delta).detach()
        rgb = stage5a.decode_rgb(engine, latent)
    return {
        "latent": latent,
        "rgb": rgb,
        "curve": curve,
        "first_gradient_norm": first_gradient_norm,
        "objective_decreased": curve[-1]["objective"] < curve[0]["objective"],
        "all_values_finite": all(
            math.isfinite(value)
            for row in curve for value in row.values()
            if isinstance(value, float)),
    }


def two_token_ring(payload: dict) -> torch.Tensor:
    core = (payload["latent_mask"].reshape(1, 1, 18, 32) > 0).float()
    support = F.interpolate(
        payload["support_mask"].reshape(1, 1, 9, 16),
        size=(18, 32), mode="nearest")
    return (
        F.max_pool2d(core, kernel_size=5, stride=1, padding=2) - core
    ).clamp(0.0, 1.0) * support


def seam_objective(
        engine, stage1_latent: torch.Tensor,
        stage1_rgb: torch.Tensor, texture_target: torch.Tensor,
        sparse_rgb: torch.Tensor, ring: torch.Tensor,
        masks: dict[str, torch.Tensor], raw_seam: torch.Tensor
        ) -> tuple[torch.Tensor, dict, torch.Tensor]:
    seam_delta = SEAM_MAX_DELTA * torch.tanh(raw_seam) * ring[:, :, None]
    latent = stage1_latent + seam_delta
    decoded = stage5c.decode_tensor(engine, latent)
    roi = stage5c.masked_rgb_l1(decoded, stage1_rgb, masks["roi"])
    boundary = stage5c.masked_rgb_l1(
        decoded, texture_target, masks["boundary"])
    gap = stage5c.masked_rgb_l1(decoded, sparse_rgb, masks["gap"])
    outside = stage5c.masked_rgb_l1(decoded, sparse_rgb, masks["outside"])
    delta_l2 = (
        (seam_delta.square() * ring[:, :, None]).sum()
        / (ring.sum() * seam_delta.shape[2]).clamp_min(1.0))
    loss = roi + boundary + gap + 0.25 * outside + 0.002 * delta_l2
    return loss, {
        "objective": float(loss.detach().cpu()),
        "roi_preservation_l1": float(roi.detach().cpu()),
        "boundary_target_l1": float(boundary.detach().cpu()),
        "gap_preservation_l1": float(gap.detach().cpu()),
        "outside_preservation_l1": float(outside.detach().cpu()),
        "seam_delta_l2": float(delta_l2.detach().cpu()),
    }, latent


def second_stage(
        engine, payload: dict, sparse: torch.Tensor,
        stage1_latent: torch.Tensor, texture_target: np.ndarray,
        ring: torch.Tensor) -> dict:
    texture_tensor = torch.from_numpy(
        texture_target / 255.0
    ).permute(2, 0, 1)[None].to(engine.device)
    with torch.no_grad():
        stage1_rgb_tensor = stage5c.decode_tensor(
            engine, stage1_latent).detach()
        sparse_rgb_tensor = stage5c.decode_tensor(engine, sparse).detach()
    masks = stage5f.torch_regions(
        stage5f.exhaustive_regions(payload), engine.device)
    raw_seam = torch.nn.Parameter(torch.zeros_like(stage1_latent))
    optimizer = torch.optim.Adam(
        [raw_seam], lr=SEAM_LEARNING_RATE, weight_decay=0.0)
    curve = []
    with torch.no_grad():
        _, initial, _ = seam_objective(
            engine, stage1_latent, stage1_rgb_tensor, texture_tensor,
            sparse_rgb_tensor, ring, masks, raw_seam)
    curve.append({"step": 0, **initial})
    first_gradient_norm = None
    for step in range(1, SEAM_STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        loss, _, _ = seam_objective(
            engine, stage1_latent, stage1_rgb_tensor, texture_tensor,
            sparse_rgb_tensor, ring, masks, raw_seam)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite seam loss at {step}")
        loss.backward()
        gradient = raw_seam.grad
        if gradient is None or not torch.isfinite(gradient).all():
            raise RuntimeError(f"invalid seam gradient at {step}")
        gradient_norm = float(gradient.detach().cpu().double().norm())
        if step == 1:
            first_gradient_norm = gradient_norm
        if not math.isfinite(gradient_norm) or gradient_norm <= 0.0:
            raise RuntimeError(f"non-positive seam gradient at {step}")
        optimizer.step()
        with torch.no_grad():
            _, parts, _ = seam_objective(
                engine, stage1_latent, stage1_rgb_tensor, texture_tensor,
                sparse_rgb_tensor, ring, masks, raw_seam)
        curve.append({"step": step, **parts})
    with torch.no_grad():
        seam_delta = (
            SEAM_MAX_DELTA * torch.tanh(raw_seam) * ring[:, :, None])
        latent = stage1_latent + seam_delta
        rgb = stage5a.decode_rgb(engine, latent)
        maximum_inside = float(seam_delta.abs().max().cpu())
        maximum_outside = float(
            (seam_delta * (1.0 - ring[:, :, None])).abs().max().cpu())
    return {
        "latent": latent.detach(),
        "rgb": rgb,
        "curve": curve,
        "first_gradient_norm": first_gradient_norm,
        "objective_decreased": curve[-1]["objective"] < curve[0]["objective"],
        "all_values_finite": all(
            math.isfinite(value)
            for row in curve for value in row.values()
            if isinstance(value, float)),
        "maximum_delta_inside": maximum_inside,
        "maximum_delta_outside": maximum_outside,
    }


def write_contact(
        path: Path, target: np.ndarray, sparse: np.ndarray,
        texture_target: np.ndarray, stage1: np.ndarray,
        final: np.ndarray) -> None:
    images = (
        ("destroyed Minecraft target", target),
        ("Sparse OASIS input", sparse),
        ("context-texture target (training only)", texture_target),
        ("reproduced Stage-5H texture fill", stage1),
        ("Stage-5I ring-compensated result", final),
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
    if parent.get("status") != "NO_GO_V8_STAGE5H_CONTEXT_TEXTURE_ORACLE":
        raise RuntimeError("Stage 5I requires the locked Stage-5H result")
    if visual.get("status") != "PARTIAL_V8_STAGE5H_VISUAL_IMPROVEMENT_NUMERIC_NO_GO":
        raise RuntimeError("Stage 5I requires Stage-5H visual diagnosis")
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise RuntimeError("Stage-5I output must be new or empty")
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
    texture_target_float, source_audit = stage5h.build_texture_target(
        sparse_rgb, regions)
    texture_target = np.rint(texture_target_float).astype(np.uint8)

    started = time.perf_counter()
    stage1 = first_stage(
        engine, payload, sparse_latent, texture_target_float)
    stage1_metrics = stage5f.sample_metrics(
        stage1["rgb"], texture_target, sparse_rgb, regions)
    recorded_stage1 = parent["metrics"]["optimized_to_texture_target"]
    reproduction_difference = {
        metric: abs(stage1_metrics[metric] - recorded_stage1[metric])
        for metric in recorded_stage1
    }
    reproduced = all(value <= 1.0e-4 for value in reproduction_difference.values())
    if not reproduced:
        raise RuntimeError(
            f"Stage-5H reproduction failed: {reproduction_difference}")

    ring = two_token_ring(payload).to(engine.device)
    stage2 = second_stage(
        engine, payload, sparse_latent, stage1["latent"],
        texture_target_float, ring)
    final_metrics = stage5f.sample_metrics(
        stage2["rgb"], texture_target, sparse_rgb, regions)
    raw_metrics = stage5f.sample_metrics(
        stage2["rgb"], raw_target, sparse_rgb, regions)
    intact_roi_mae = stage5a.region_mae(
        stage2["rgb"], intact, regions["roi"])
    edit_region = regions["roi"] | regions["boundary"]
    texture_tv = {
        "stage1": stage5h.texture_total_variation(stage1["rgb"], edit_region),
        "final": stage5h.texture_total_variation(stage2["rgb"], edit_region),
    }
    texture_tv["retained_stage1_fraction"] = (
        texture_tv["final"] / max(texture_tv["stage1"], 1.0e-12))
    boundary_improvement = stage5a.relative_improvement(
        stage1_metrics["boundary_target_mae"],
        final_metrics["boundary_target_mae"])
    roi_worsening = (
        final_metrics["roi_target_mae"] - stage1_metrics["roi_target_mae"])

    checks = {
        "stage5h_reproduced_within_1e_4": reproduced,
        "boundary_improvement_at_least_15pct": boundary_improvement >= 15.0,
        "roi_worsening_at_most_0_20": roi_worsening <= 0.20,
        "raw_destroyed_roi_closer_than_intact": (
            raw_metrics["roi_target_mae"] < intact_roi_mae),
        "texture_tv_retains_at_least_95pct": (
            texture_tv["retained_stage1_fraction"] >= 0.95),
        "gap_change_from_sparse_at_most_2": (
            final_metrics["gap_change_from_sparse_mae"] <= 2.0),
        "outside_change_from_sparse_at_most_1": (
            final_metrics["outside_change_from_sparse_mae"] <= 1.0),
        "ring_has_exactly_64_cells": int(ring.sum().item()) == 64,
        "seam_delta_zero_outside_ring": stage2["maximum_delta_outside"] == 0.0,
        "seam_delta_bounded": stage2["maximum_delta_inside"] <= SEAM_MAX_DELTA,
        "first_stage_objective_decreased": stage1["objective_decreased"],
        "seam_objective_decreased": stage2["objective_decreased"],
        "both_first_gradients_positive": (
            stage1["first_gradient_norm"] > 0.0
            and stage2["first_gradient_norm"] > 0.0),
        "all_values_finite": (
            stage1["all_values_finite"] and stage2["all_values_finite"]),
        "oasis_frozen": not any(
            parameter.requires_grad for parameter in engine.model.parameters()),
        "vae_frozen": not any(
            parameter.requires_grad for parameter in engine.vae.parameters()),
        "v7_frozen": not any(
            parameter.requires_grad for parameter in v7.parameters()),
        "v7_gate_zero": float(v7.gate.detach().cpu()) == 0.0,
    }
    passed = all(checks.values())
    contact = OUTPUT / "ring_boundary_compensation_contact.png"
    write_contact(
        contact, raw_target, sparse_rgb, texture_target,
        stage1["rgb"], stage2["rgb"])
    report = {
        "status": (
            "PASS_V8_STAGE5I_RING_BOUNDARY_COMPENSATION_NUMERIC"
            if passed else "NO_GO_V8_STAGE5I_RING_BOUNDARY_COMPENSATION"),
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "scope": (
            "single Train-only two-stage texture/seam oracle; "
            "mandatory visual review; not learned"),
        "configuration": {
            "pair_id": PAIR_ID,
            "seed": stage5a.ORACLE_SEED,
            "source_audit": source_audit,
            "first_stage_steps": stage5c.FORMAL_STEPS,
            "seam_steps": SEAM_STEPS,
            "seam_learning_rate": SEAM_LEARNING_RATE,
            "seam_max_delta": SEAM_MAX_DELTA,
            "ring_cells": int(ring.sum().item()),
        },
        "stage5h_reproduction_absolute_difference": reproduction_difference,
        "metrics": {
            "stage1_to_texture_target": stage1_metrics,
            "final_to_texture_target": final_metrics,
            "final_to_raw_destroyed": raw_metrics,
            "final_to_intact_roi_mae": intact_roi_mae,
            "texture_total_variation": texture_tv,
        },
        "effects": {
            "boundary_improvement_vs_stage1_pct": boundary_improvement,
            "roi_worsening_vs_stage1": roi_worsening,
            "gap_change_from_sparse_mae": (
                final_metrics["gap_change_from_sparse_mae"]),
            "outside_change_from_sparse_mae": (
                final_metrics["outside_change_from_sparse_mae"]),
        },
        "optimization": {
            "stage1_curve": stage1["curve"],
            "seam_curve": stage2["curve"],
            "seam_maximum_delta_inside": stage2["maximum_delta_inside"],
            "seam_maximum_delta_outside": stage2["maximum_delta_outside"],
        },
        "checks": checks,
        "sealed_test_accessed": False,
        "elapsed_seconds": time.perf_counter() - started,
        "artifacts": {
            "report": str((OUTPUT / "report.json").relative_to(ROOT)),
            "contact": str(contact.relative_to(ROOT)),
        },
        "next_action": (
            "perform mandatory visual review, then audit automatic texture retrieval"
            if passed else "diagnose seam compensation before any scaling"),
        "claim_boundary": (
            "single Train two-stage oracle; not learned, generalized or "
            "composited output"),
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "effects": report["effects"],
        "metrics": report["metrics"],
        "checks": checks,
        "report": report["artifacts"]["report"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
