"""Run the locked decoder-aware local latent oracle for Visual Coupler v8."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from einops import rearrange
from PIL import Image, ImageDraw, ImageFont
from torch.nn import functional as F

import run_visual_coupler_v8_stage5a_feasibility as stage5a
import run_visual_coupler_v8_stage5b_feathered_oracle as stage5b
from oasis_engine import SCALING, OasisEngine
from spatial_state_adapter import (
    GeometryBoundedSceneConditionedVisualCoupler,
)


ROOT = Path(__file__).resolve().parent
SMOKE_OUTPUT = ROOT / "outputs/visual_coupler_v8_stage5c_decoder_oracle_smoke"
FULL_OUTPUT = ROOT / "outputs/visual_coupler_v8_stage5c_decoder_oracle"
PARENT = ROOT / "outputs/visual_coupler_v8_stage5b_feathered_oracle/report.json"
PROTOCOL = (
    ROOT
    / "research/VISUAL_COUPLER_V8_STAGE5C_DECODER_AWARE_LATENT_ORACLE_2026-07-29.md"
)
LEARNING_RATE = 0.05
FORMAL_STEPS = 48
SMOKE_STEPS = 4
MAX_DELTA = 2.5
LOSS_WEIGHTS = {
    "roi": 1.0,
    "boundary": 1.0,
    "outside_preservation": 0.25,
    "delta_l2": 0.002,
}


def decode_tensor(engine: OasisEngine, latent: torch.Tensor) -> torch.Tensor:
    return (
        engine.vae.decode(
            rearrange(latent, "b t c h w -> (b t) (h w) c") / SCALING)
        + 1.0) / 2.0


def pixel_masks(payload: dict, device: torch.device) -> dict[str, torch.Tensor]:
    region = stage5a.regions(payload)
    return {
        name: torch.from_numpy(mask.astype(np.float32))[None, None].to(device)
        for name, mask in region.items()
    }


def masked_rgb_l1(
        prediction: torch.Tensor, target: torch.Tensor,
        mask: torch.Tensor) -> torch.Tensor:
    error = (prediction - target).abs().mean(dim=1, keepdim=True)
    return (error * mask).sum() / mask.sum().clamp_min(1.0)


def objective(
        engine: OasisEngine, sparse: torch.Tensor,
        target_rgb: torch.Tensor, sparse_rgb: torch.Tensor,
        support: torch.Tensor, masks: dict[str, torch.Tensor],
        raw_delta: torch.Tensor) -> tuple[torch.Tensor, dict, torch.Tensor]:
    delta = MAX_DELTA * torch.tanh(raw_delta)
    latent = sparse + support * delta
    decoded = decode_tensor(engine, latent)
    roi = masked_rgb_l1(decoded, target_rgb, masks["roi"])
    boundary = masked_rgb_l1(decoded, target_rgb, masks["boundary"])
    outside = masked_rgb_l1(decoded, sparse_rgb, masks["outside"])
    delta_l2 = (
        (delta.square() * support).sum()
        / (support.sum() * delta.shape[2]).clamp_min(1.0))
    loss = (
        LOSS_WEIGHTS["roi"] * roi
        + LOSS_WEIGHTS["boundary"] * boundary
        + LOSS_WEIGHTS["outside_preservation"] * outside
        + LOSS_WEIGHTS["delta_l2"] * delta_l2)
    parts = {
        "objective": float(loss.detach().cpu()),
        "roi_l1": float(roi.detach().cpu()),
        "boundary_l1": float(boundary.detach().cpu()),
        "outside_preservation_l1": float(outside.detach().cpu()),
        "delta_l2": float(delta_l2.detach().cpu()),
    }
    return loss, parts, latent


def feather_alpha(payload: dict) -> torch.Tensor:
    support = F.interpolate(
        payload["support_mask"].reshape(1, 1, 9, 16),
        size=(18, 32), mode="nearest")
    latent_mask = payload["latent_mask"].reshape(1, 1, 18, 32)
    dilated_one = F.max_pool2d(
        latent_mask, kernel_size=3, stride=1, padding=1)
    dilated_two = F.max_pool2d(
        dilated_one, kernel_size=3, stride=1, padding=1)
    return (
        latent_mask
        + (2.0 / 3.0) * (dilated_one - latent_mask).clamp(0.0, 1.0)
        + (1.0 / 3.0) * (dilated_two - dilated_one).clamp(0.0, 1.0)
    ).clamp(0.0, 1.0) * support


def optimize_sample(
        engine: OasisEngine, payload: dict,
        sparse: torch.Tensor, steps: int) -> dict:
    target_array = stage5a.load_rgb(payload["target_path"])
    target_rgb = torch.from_numpy(
        target_array.astype(np.float32) / 255.0
    ).permute(2, 0, 1)[None].to(engine.device)
    with torch.no_grad():
        sparse_rgb = decode_tensor(engine, sparse).detach()
    masks = pixel_masks(payload, engine.device)
    support_2d = F.interpolate(
        payload["support_mask"].reshape(1, 1, 9, 16),
        size=(18, 32), mode="nearest")
    support = support_2d[:, :, None]
    raw_delta = torch.nn.Parameter(torch.zeros_like(sparse))
    optimizer = torch.optim.Adam(
        [raw_delta], lr=LEARNING_RATE, weight_decay=0.0)
    curve = []
    first_gradient_norm = None
    with torch.no_grad():
        _, initial_parts, _ = objective(
            engine, sparse, target_rgb, sparse_rgb,
            support, masks, raw_delta)
    curve.append({"step": 0, **initial_parts})

    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss, parts, _ = objective(
            engine, sparse, target_rgb, sparse_rgb,
            support, masks, raw_delta)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite decoder objective at step {step}")
        loss.backward()
        gradient = raw_delta.grad
        if gradient is None or not torch.isfinite(gradient).all():
            raise RuntimeError(f"invalid decoder gradient at step {step}")
        gradient_norm = float(gradient.detach().cpu().double().norm())
        gradient_max = float(gradient.detach().abs().max().cpu())
        if step == 1:
            first_gradient_norm = gradient_norm
        if not math.isfinite(gradient_norm) or gradient_norm <= 0.0:
            raise RuntimeError(f"non-positive decoder gradient at step {step}")
        optimizer.step()
        with torch.no_grad():
            _, updated_parts, _ = objective(
                engine, sparse, target_rgb, sparse_rgb,
                support, masks, raw_delta)
        curve.append({
            "step": step,
            **updated_parts,
            "gradient_norm_before_step": gradient_norm,
            "gradient_max_abs_before_step": gradient_max,
        })

    with torch.no_grad():
        delta = MAX_DELTA * torch.tanh(raw_delta)
        optimized = sparse + support * delta
        optimized_rgb = stage5a.decode_rgb(engine, optimized)
        maximum_outside = float(
            (delta * (1.0 - support)).abs().max().cpu())
        maximum_inside = float((delta * support).abs().max().cpu())
    result = {
        "initial_objective": curve[0]["objective"],
        "final_objective": curve[-1]["objective"],
        "first_gradient_norm": first_gradient_norm,
        "curve": curve,
        "maximum_delta_inside": maximum_inside,
        "maximum_delta_outside": maximum_outside,
        "objective_decreased": (
            curve[-1]["objective"] < curve[0]["objective"]),
        "all_curve_values_finite": all(
            math.isfinite(value)
            for row in curve
            for value in row.values()
            if isinstance(value, float)),
        "optimized_rgb": optimized_rgb,
        "target_rgb": target_array,
        "sparse_rgb": (
            sparse_rgb.clamp(0.0, 1.0)[0].permute(1, 2, 0).cpu().numpy()
            * 255.0).round().astype(np.uint8),
    }
    del optimizer, raw_delta
    return result


def aggregate(rows: list[dict]) -> dict:
    conditions = ("sparse", "feather", "optimized")
    metric_names = ("roi_mae", "boundary_mae", "outside_mae")
    scenes = {}
    for scene_id in stage5a.TRAIN_SCENES:
        selected = [row for row in rows if row["scene_id"] == scene_id]
        if len(selected) != 4:
            raise RuntimeError(f"unexpected Stage-5C scene count: {scene_id}")
        scenes[scene_id] = {
            condition: {
                metric: stage5a.mean([
                    row[condition][metric] for row in selected])
                for metric in metric_names
            }
            for condition in conditions
        }
    macro = {
        condition: {
            metric: stage5a.mean([
                scenes[scene_id][condition][metric]
                for scene_id in stage5a.TRAIN_SCENES])
            for metric in metric_names
        }
        for condition in conditions
    }
    scene_effects = {}
    for scene_id in stage5a.TRAIN_SCENES:
        sparse = scenes[scene_id]["sparse"]
        optimized = scenes[scene_id]["optimized"]
        scene_effects[scene_id] = {
            "roi_relative_improvement_pct": stage5a.relative_improvement(
                sparse["roi_mae"], optimized["roi_mae"]),
            "boundary_relative_improvement_pct": stage5a.relative_improvement(
                sparse["boundary_mae"], optimized["boundary_mae"]),
            "outside_worsening": (
                optimized["outside_mae"] - sparse["outside_mae"]),
        }
    feather_roi_gain = stage5a.relative_improvement(
        macro["sparse"]["roi_mae"], macro["feather"]["roi_mae"])
    optimized_roi_gain = stage5a.relative_improvement(
        macro["sparse"]["roi_mae"], macro["optimized"]["roi_mae"])
    effects = {
        "roi_relative_improvement_vs_sparse_pct": optimized_roi_gain,
        "boundary_relative_improvement_vs_sparse_pct": (
            stage5a.relative_improvement(
                macro["sparse"]["boundary_mae"],
                macro["optimized"]["boundary_mae"])),
        "outside_worsening_vs_sparse": (
            macro["optimized"]["outside_mae"]
            - macro["sparse"]["outside_mae"]),
        "feather_roi_gain_pct": feather_roi_gain,
        "retained_feather_roi_gain_fraction": (
            optimized_roi_gain / max(feather_roi_gain, 1.0e-12)),
        "boundary_relative_improvement_vs_feather_pct": (
            stage5a.relative_improvement(
                macro["feather"]["boundary_mae"],
                macro["optimized"]["boundary_mae"])),
    }
    return {
        "scenes": scenes,
        "macro": macro,
        "scene_effects": scene_effects,
        "effects": effects,
    }


def write_contact(path: Path, samples: list[dict]) -> None:
    width, height, header = 640, 360, 44
    labels = (
        "intact prompt", "destroyed GT", "sparse memory",
        "Stage-5B feather oracle", "decoder-aware optimized oracle")
    canvas = Image.new(
        "RGB", (width * len(labels), (height + header) * len(samples)),
        (242, 244, 248))
    try:
        font = ImageFont.truetype(
            "/System/Library/Fonts/Supplemental/Arial.ttf", 17)
    except OSError:
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(canvas)
    for row, sample in enumerate(samples):
        y = row * (height + header)
        images = (
            sample["prompt"], sample["target"], sample["sparse"],
            sample["feather"], sample["optimized"])
        for column, (label, image) in enumerate(zip(labels, images)):
            x = column * width
            canvas.paste(Image.fromarray(image), (x, y + header))
            draw.text(
                (x + 8, y + 12), f"{sample['scene_id']} | {label}",
                font=font, fill=(25, 32, 44))
    canvas.save(path)


def load_train() -> tuple[dict, list[dict], dict[str, dict[str, int]]]:
    report = stage5a.read_json(stage5a.TRAIN_SOURCE / "report.json")
    if report.get("status") != "PASS_V7_TRAIN_CACHE":
        raise RuntimeError("unaccepted Train cache")
    records = stage5a.read_jsonl(
        stage5a.TRAIN_SOURCE / "train_manifest.jsonl")
    if (
            len(records) != 384
            or any(
                row["split"] != "train"
                or row["scene_id"].startswith(("v7_d", "v7_x"))
                for row in records)):
        raise RuntimeError("Stage 5C Train-only boundary failed")
    cache = torch.load(
        stage5a.TRAIN_SOURCE / "train_cache.pt",
        map_location="cpu", weights_only=True)
    return cache, records, stage5a.pair_index(records)


def make_engine() -> tuple[OasisEngine, GeometryBoundedSceneConditionedVisualCoupler]:
    if not torch.backends.mps.is_available():
        raise RuntimeError("Stage 5C requires MPS")
    engine = OasisEngine(
        context_frames=8, ddim_steps=10, window_mode="exact",
        sampler="ddim", oasis_ckpt="oasis500m.pt",
        vae_ckpt="vit-l-20.pt")
    engine.model.requires_grad_(False).eval()
    engine.vae.requires_grad_(False).eval()
    adapter = engine.install_spatial_state_adapter(
        None, state_dim=64, bottleneck=128,
        architecture="geometry_bounded_scene_conditioned_v7",
        token_bottleneck=64, pose_dim=6)
    if not isinstance(adapter, GeometryBoundedSceneConditionedVisualCoupler):
        raise RuntimeError("wrong disabled v7 module in Stage 5C")
    with torch.no_grad():
        adapter.gate.zero_()
    return engine, adapter


def run_smoke() -> None:
    if SMOKE_OUTPUT.exists() and any(SMOKE_OUTPUT.iterdir()):
        raise RuntimeError("Stage-5C smoke output must be new or empty")
    SMOKE_OUTPUT.mkdir(parents=True, exist_ok=True)
    cache, records, pairs = load_train()
    engine, adapter = make_engine()
    pair_id = "v7_t00_right_tick288"
    payload = stage5a.payload_for_index(
        cache, records, pairs[pair_id]["destroyed"], engine.device)
    sparse = stage5a.sparse_rollout(engine, payload, stage5a.ORACLE_SEED)
    result = optimize_sample(engine, payload, sparse, SMOKE_STEPS)
    checks = {
        "objective_decreased": result["objective_decreased"],
        "positive_first_gradient": result["first_gradient_norm"] > 0.0,
        "all_values_finite": result["all_curve_values_finite"],
        "delta_zero_outside_support": result["maximum_delta_outside"] == 0.0,
        "delta_bounded": result["maximum_delta_inside"] <= MAX_DELTA,
        "oasis_frozen": not any(
            parameter.requires_grad for parameter in engine.model.parameters()),
        "vae_frozen": not any(
            parameter.requires_grad for parameter in engine.vae.parameters()),
        "v7_gate_zero": float(adapter.gate.detach().cpu()) == 0.0,
    }
    report = {
        "status": (
            "PASS_V8_STAGE5C_SMOKE"
            if all(checks.values()) else "NO_GO_V8_STAGE5C_SMOKE"),
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "pair_id": pair_id,
        "steps": SMOKE_STEPS,
        "checks": checks,
        "optimization": {
            key: value for key, value in result.items()
            if key not in ("optimized_rgb", "target_rgb", "sparse_rgb")
        },
        "sealed_test_accessed": False,
    }
    (SMOKE_OUTPUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


def run_full() -> None:
    if FULL_OUTPUT.exists() and any(FULL_OUTPUT.iterdir()):
        raise RuntimeError("Stage-5C formal output must be new or empty")
    FULL_OUTPUT.mkdir(parents=True, exist_ok=True)
    smoke = stage5a.read_json(SMOKE_OUTPUT / "report.json")
    if smoke.get("status") != "PASS_V8_STAGE5C_SMOKE":
        raise RuntimeError("formal Stage 5C requires PASS smoke")
    parent = stage5a.read_json(PARENT)
    if parent.get("status") != "NO_GO_V8_STAGE5B_FEATHERED_ORACLE":
        raise RuntimeError("Stage-5C parent result changed")
    cache, records, pairs = load_train()
    engine, adapter = make_engine()
    pair_ids = [
        f"{scene_id}_{direction}_tick{tick:03d}"
        for scene_id in stage5a.TRAIN_SCENES
        for direction in stage5a.SAMPLE_DIRECTIONS
        for tick in stage5a.SAMPLE_TICKS
    ]
    if len(pair_ids) != 24 or any(pair_id not in pairs for pair_id in pair_ids):
        raise RuntimeError("locked Stage-5C sample set is incomplete")

    rows = []
    samples = []
    optimization_rows = []
    started = time.perf_counter()
    for offset, pair_id in enumerate(pair_ids):
        index = pairs[pair_id]["destroyed"]
        payload = stage5a.payload_for_index(
            cache, records, index, engine.device)
        sparse = stage5a.sparse_rollout(
            engine, payload, stage5a.ORACLE_SEED + offset)
        alpha = feather_alpha(payload)
        feather = sparse + alpha[:, :, None] * (payload["target"] - sparse)
        optimized = optimize_sample(
            engine, payload, sparse.detach(), FORMAL_STEPS)
        sparse_rgb = optimized["sparse_rgb"]
        feather_rgb = stage5a.decode_rgb(engine, feather)
        optimized_rgb = optimized["optimized_rgb"]
        target_rgb = optimized["target_rgb"]
        region = stage5a.regions(payload)
        rows.append({
            "pair_id": pair_id,
            "scene_id": payload["record"]["scene_id"],
            "direction": payload["record"]["direction"],
            "tick": int(payload["record"]["source_tick"]),
            "seed": stage5a.ORACLE_SEED + offset,
            "sparse": stage5a.metrics(sparse_rgb, target_rgb, region),
            "feather": stage5a.metrics(feather_rgb, target_rgb, region),
            "optimized": stage5a.metrics(optimized_rgb, target_rgb, region),
        })
        optimization_row = {"pair_id": pair_id}
        optimization_row.update({
            key: value for key, value in optimized.items()
            if key not in ("optimized_rgb", "target_rgb", "sparse_rgb")
        })
        optimization_rows.append(optimization_row)
        if (
                payload["record"]["direction"] == "right"
                and payload["record"]["source_tick"] == 288):
            samples.append({
                "scene_id": payload["record"]["scene_id"],
                "prompt": stage5a.load_rgb(payload["prompt"]),
                "target": target_rgb,
                "sparse": sparse_rgb,
                "feather": feather_rgb,
                "optimized": optimized_rgb,
            })
        if (offset + 1) % 2 == 0:
            print(json.dumps({
                "phase": "decoder_oracle",
                "completed": offset + 1,
                "total": len(pair_ids),
                "elapsed_seconds": time.perf_counter() - started,
            }), flush=True)
        del optimized
        if (offset + 1) % 4 == 0:
            torch.mps.empty_cache()
    if len(samples) != 6:
        raise RuntimeError("Stage-5C contact sample coverage failed")

    result = aggregate(rows)
    parent_feather = parent["aggregate"]["macro"]["feather"]
    reproduction = {
        metric: abs(result["macro"]["feather"][metric] - parent_feather[metric])
        for metric in ("roi_mae", "boundary_mae", "outside_mae")
    }
    reproduced = all(value <= 1.0e-4 for value in reproduction.values())
    effects = result["effects"]
    checks = {
        "roi_improvement_vs_sparse_at_least_20pct": (
            effects["roi_relative_improvement_vs_sparse_pct"] >= 20.0),
        "boundary_improvement_vs_sparse_at_least_5pct": (
            effects["boundary_relative_improvement_vs_sparse_pct"] >= 5.0),
        "retains_at_least_75pct_feather_roi_gain": (
            effects["retained_feather_roi_gain_fraction"] >= 0.75),
        "boundary_improvement_vs_feather_at_least_5pct": (
            effects["boundary_relative_improvement_vs_feather_pct"] >= 5.0),
        "at_least_four_scenes_improve_roi_and_boundary": sum(
            value["roi_relative_improvement_pct"] > 0.0
            and value["boundary_relative_improvement_pct"] > 0.0
            for value in result["scene_effects"].values()) >= 4,
        "macro_outside_worsening_at_most_2": (
            effects["outside_worsening_vs_sparse"] <= 2.0),
        "no_scene_outside_worsening_above_5": all(
            value["outside_worsening"] <= 5.0
            for value in result["scene_effects"].values()),
        "every_objective_decreased": all(
            row["objective_decreased"] for row in optimization_rows),
        "all_optimization_values_finite": all(
            row["all_curve_values_finite"] for row in optimization_rows),
        "every_delta_zero_outside": all(
            row["maximum_delta_outside"] == 0.0
            for row in optimization_rows),
        "every_delta_bounded": all(
            row["maximum_delta_inside"] <= MAX_DELTA
            for row in optimization_rows),
        "feather_reproduced_within_1e_4": reproduced,
    }
    passed = all(checks.values())
    contact = FULL_OUTPUT / "decoder_aware_oracle_contact.png"
    write_contact(contact, samples)
    report = {
        "status": (
            "PASS_V8_STAGE5C_DECODER_ORACLE"
            if passed else "NO_GO_V8_STAGE5C_DECODER_ORACLE"),
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "scope": (
            "24 destroyed Train-only per-sample optimization oracles; "
            "not a learned module; no Dev/Test access"),
        "configuration": {
            "steps": FORMAL_STEPS,
            "learning_rate": LEARNING_RATE,
            "max_delta": MAX_DELTA,
            "loss_weights": LOSS_WEIGHTS,
        },
        "rows": rows,
        "optimization": optimization_rows,
        "aggregate": result,
        "checks": checks,
        "feather_reproduction_absolute_difference": reproduction,
        "oasis_frozen": not any(
            parameter.requires_grad for parameter in engine.model.parameters()),
        "vae_frozen": not any(
            parameter.requires_grad for parameter in engine.vae.parameters()),
        "v7_gate_zero": float(adapter.gate.detach().cpu()) == 0.0,
        "sealed_test_accessed": False,
        "elapsed_seconds": time.perf_counter() - started,
        "artifacts": {
            "report": str((FULL_OUTPUT / "report.json").relative_to(ROOT)),
            "contact": str(contact.relative_to(ROOT)),
        },
        "next_action": (
            "implement one minimal Train-only residual-head overfit smoke"
            if passed
            else "do not train residual head; change support geometry or decoder coupling"),
        "claim_boundary": (
            "per-sample target-RGB optimization oracle only; not deployable, "
            "learned, transferred or causal"),
    }
    (FULL_OUTPUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "effects": effects,
        "checks": checks,
        "report": report["artifacts"]["report"],
    }, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), required=True)
    args = parser.parse_args()
    if not PROTOCOL.is_file():
        raise FileNotFoundError(PROTOCOL)
    if args.mode == "smoke":
        run_smoke()
    else:
        run_full()


if __name__ == "__main__":
    main()
