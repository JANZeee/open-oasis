"""Run the locked exhaustive-support decoder-aware oracle for Visual Coupler v8."""
from __future__ import annotations

import argparse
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


ROOT = Path(__file__).resolve().parent
SMOKE_OUTPUT = ROOT / "outputs/visual_coupler_v8_stage5f_exhaustive_support_smoke"
FULL_OUTPUT = ROOT / "outputs/visual_coupler_v8_stage5f_exhaustive_support_oracle"
PROTOCOL = (
    ROOT
    / "research/VISUAL_COUPLER_V8_STAGE5F_EXHAUSTIVE_SUPPORT_ORACLE_2026-07-29.md"
)
PARENT = ROOT / "outputs/visual_coupler_v8_stage5e_oracle_delta_distillation/report.json"
PARENT_DIAGNOSTIC = (
    ROOT
    / "outputs/visual_coupler_v8_stage5e_oracle_delta_distillation/support_gap_diagnostic.json"
)
STAGE5C_CONTACT = (
    ROOT
    / "outputs/visual_coupler_v8_stage5c_decoder_oracle/decoder_aware_oracle_contact.png"
)
STAGE5E_CONTACT = (
    ROOT
    / "outputs/visual_coupler_v8_stage5e_oracle_delta_distillation/oracle_delta_distillation_contact.png"
)
PAIR_ID = "v7_t00_right_tick288"
LOSS_WEIGHTS = {
    "roi_target": 1.0,
    "boundary_target": 1.0,
    "gap_preservation": 1.0,
    "outside_preservation": 0.25,
    "delta_l2": 0.002,
}


def exhaustive_regions(payload: dict) -> dict[str, np.ndarray]:
    legacy = stage5a.regions(payload)
    roi = legacy["roi"]
    boundary = legacy["boundary"]
    outside = legacy["outside"]
    support = ~outside
    gap = support & ~roi & ~boundary
    regions = {
        "roi": roi,
        "boundary": boundary,
        "gap": gap,
        "outside": outside,
        "full_support": support,
    }
    primary = (roi, boundary, gap, outside)
    if any(not mask.any() for mask in primary):
        raise RuntimeError("Stage-5F region is empty")
    overlap = sum(mask.astype(np.uint8) for mask in primary)
    if not np.all(overlap == 1):
        raise RuntimeError("Stage-5F partition is not exhaustive and exclusive")
    return regions


def torch_regions(
        regions: dict[str, np.ndarray], device: torch.device
        ) -> dict[str, torch.Tensor]:
    return {
        name: torch.from_numpy(mask.astype(np.float32))[None, None].to(device)
        for name, mask in regions.items()
    }


def objective(
        engine, sparse: torch.Tensor, target_rgb: torch.Tensor,
        sparse_rgb: torch.Tensor, latent_support: torch.Tensor,
        masks: dict[str, torch.Tensor], raw_delta: torch.Tensor
        ) -> tuple[torch.Tensor, dict, torch.Tensor]:
    delta = stage5c.MAX_DELTA * torch.tanh(raw_delta)
    latent = sparse + latent_support * delta
    decoded = stage5c.decode_tensor(engine, latent)
    roi = stage5c.masked_rgb_l1(decoded, target_rgb, masks["roi"])
    boundary = stage5c.masked_rgb_l1(
        decoded, target_rgb, masks["boundary"])
    gap = stage5c.masked_rgb_l1(decoded, sparse_rgb, masks["gap"])
    outside = stage5c.masked_rgb_l1(
        decoded, sparse_rgb, masks["outside"])
    delta_l2 = (
        (delta.square() * latent_support).sum()
        / (latent_support.sum() * delta.shape[2]).clamp_min(1.0))
    loss = (
        LOSS_WEIGHTS["roi_target"] * roi
        + LOSS_WEIGHTS["boundary_target"] * boundary
        + LOSS_WEIGHTS["gap_preservation"] * gap
        + LOSS_WEIGHTS["outside_preservation"] * outside
        + LOSS_WEIGHTS["delta_l2"] * delta_l2)
    return loss, {
        "objective": float(loss.detach().cpu()),
        "roi_target_l1": float(roi.detach().cpu()),
        "boundary_target_l1": float(boundary.detach().cpu()),
        "gap_preservation_l1": float(gap.detach().cpu()),
        "outside_preservation_l1": float(outside.detach().cpu()),
        "delta_l2": float(delta_l2.detach().cpu()),
    }, latent


def optimize_sample(
        engine, payload: dict, sparse: torch.Tensor,
        steps: int = stage5c.FORMAL_STEPS) -> dict:
    target_array = stage5a.load_rgb(payload["target_path"])
    target_rgb = torch.from_numpy(
        target_array.astype(np.float32) / 255.0
    ).permute(2, 0, 1)[None].to(engine.device)
    with torch.no_grad():
        sparse_rgb_tensor = stage5c.decode_tensor(engine, sparse).detach()
    regions = exhaustive_regions(payload)
    masks = torch_regions(regions, engine.device)
    latent_support = F.interpolate(
        payload["support_mask"].reshape(1, 1, 9, 16),
        size=(18, 32), mode="nearest")[:, :, None]
    raw_delta = torch.nn.Parameter(torch.zeros_like(sparse))
    optimizer = torch.optim.Adam(
        [raw_delta], lr=stage5c.LEARNING_RATE, weight_decay=0.0)
    curve = []
    with torch.no_grad():
        _, initial, _ = objective(
            engine, sparse, target_rgb, sparse_rgb_tensor,
            latent_support, masks, raw_delta)
    curve.append({"step": 0, **initial})
    first_gradient_norm = None
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss, _, _ = objective(
            engine, sparse, target_rgb, sparse_rgb_tensor,
            latent_support, masks, raw_delta)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite Stage-5F loss at step {step}")
        loss.backward()
        gradient = raw_delta.grad
        if gradient is None or not torch.isfinite(gradient).all():
            raise RuntimeError(f"invalid Stage-5F gradient at step {step}")
        gradient_norm = float(gradient.detach().cpu().double().norm())
        if step == 1:
            first_gradient_norm = gradient_norm
        if not math.isfinite(gradient_norm) or gradient_norm <= 0.0:
            raise RuntimeError(f"non-positive Stage-5F gradient at step {step}")
        optimizer.step()
        with torch.no_grad():
            _, parts, _ = objective(
                engine, sparse, target_rgb, sparse_rgb_tensor,
                latent_support, masks, raw_delta)
        curve.append({
            "step": step,
            **parts,
            "gradient_norm_before_step": gradient_norm,
        })
    with torch.no_grad():
        delta = stage5c.MAX_DELTA * torch.tanh(raw_delta)
        optimized_latent = sparse + latent_support * delta
        optimized_rgb = stage5a.decode_rgb(engine, optimized_latent)
        sparse_rgb = stage5a.decode_rgb(engine, sparse)
        maximum_delta_inside = float((delta * latent_support).abs().max().cpu())
        maximum_delta_outside = float(
            (delta * (1.0 - latent_support)).abs().max().cpu())
    return {
        "optimized_rgb": optimized_rgb,
        "sparse_rgb": sparse_rgb,
        "target_rgb": target_array,
        "curve": curve,
        "initial_objective": curve[0]["objective"],
        "final_objective": curve[-1]["objective"],
        "first_gradient_norm": first_gradient_norm,
        "objective_decreased": curve[-1]["objective"] < curve[0]["objective"],
        "all_values_finite": all(
            math.isfinite(value)
            for row in curve for value in row.values()
            if isinstance(value, float)),
        "maximum_delta_inside": maximum_delta_inside,
        "maximum_delta_outside": maximum_delta_outside,
        "partition_pixels": {
            name: int(mask.sum())
            for name, mask in regions.items()
        },
    }


def sample_metrics(
        prediction: np.ndarray, target: np.ndarray,
        sparse: np.ndarray, regions: dict[str, np.ndarray]) -> dict[str, float]:
    return {
        "roi_target_mae": stage5a.region_mae(
            prediction, target, regions["roi"]),
        "boundary_target_mae": stage5a.region_mae(
            prediction, target, regions["boundary"]),
        "gap_target_mae": stage5a.region_mae(
            prediction, target, regions["gap"]),
        "outside_target_mae": stage5a.region_mae(
            prediction, target, regions["outside"]),
        "full_support_target_mae": stage5a.region_mae(
            prediction, target, regions["full_support"]),
        "gap_change_from_sparse_mae": stage5a.region_mae(
            prediction, sparse, regions["gap"]),
        "outside_change_from_sparse_mae": stage5a.region_mae(
            prediction, sparse, regions["outside"]),
    }


def effects(sparse: dict[str, float], optimized: dict[str, float]) -> dict:
    return {
        "roi_improvement_pct": stage5a.relative_improvement(
            sparse["roi_target_mae"], optimized["roi_target_mae"]),
        "boundary_improvement_pct": stage5a.relative_improvement(
            sparse["boundary_target_mae"],
            optimized["boundary_target_mae"]),
        "full_support_improvement_pct": stage5a.relative_improvement(
            sparse["full_support_target_mae"],
            optimized["full_support_target_mae"]),
        "gap_target_worsening": (
            optimized["gap_target_mae"] - sparse["gap_target_mae"]),
        "outside_target_worsening": (
            optimized["outside_target_mae"]
            - sparse["outside_target_mae"]),
        "gap_change_from_sparse_mae": (
            optimized["gap_change_from_sparse_mae"]),
        "outside_change_from_sparse_mae": (
            optimized["outside_change_from_sparse_mae"]),
    }


def stage5e_image() -> np.ndarray:
    array = np.asarray(Image.open(STAGE5E_CONTACT).convert("RGB"))
    return array[44:404, 4 * 640:5 * 640].copy()


def stage5c_scene_image(scene_index: int) -> np.ndarray:
    array = np.asarray(Image.open(STAGE5C_CONTACT).convert("RGB"))
    y = scene_index * 404 + 44
    return array[y:y + 360, 4 * 640:5 * 640].copy()


def write_contact(path: Path, rows: list[dict], include_stage5e: bool) -> None:
    labels = (
        ("destroyed Minecraft target", "target"),
        ("Sparse input", "sparse"),
        (("Stage-5E distilled head" if include_stage5e else
          "Stage-5C decoder oracle"), "previous"),
        ("Stage-5F exhaustive oracle", "optimized"),
    )
    width, height, header = 640, 360, 44
    canvas = Image.new(
        "RGB", (width * len(labels), (height + header) * len(rows)),
        (242, 244, 248))
    try:
        font = ImageFont.truetype(
            "/System/Library/Fonts/Supplemental/Arial.ttf", 17)
    except OSError:
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(canvas)
    for row_index, row in enumerate(rows):
        y = row_index * (height + header)
        for column, (label, key) in enumerate(labels):
            x = column * width
            canvas.paste(Image.fromarray(row[key]), (x, y + header))
            draw.text(
                (x + 8, y + 12), f"{row['scene_id']} | {label}",
                font=font, fill=(25, 32, 44))
    canvas.save(path)


def validate_parent() -> None:
    parent = stage5a.read_json(PARENT)
    diagnostic = stage5a.read_json(PARENT_DIAGNOSTIC)
    if parent.get("status") != "PASS_V8_STAGE5E_ORACLE_DELTA_DISTILLATION":
        raise RuntimeError("Stage 5F requires accepted Stage 5E")
    if (
            diagnostic.get("status") != "POSTHOC_SUPPORT_GAP_FOUND"
            or not diagnostic.get("blocks_immediate_multi_sample_scaling")):
        raise RuntimeError("Stage 5F support-gap parent diagnosis changed")


def run_smoke() -> None:
    if SMOKE_OUTPUT.exists() and any(SMOKE_OUTPUT.iterdir()):
        raise RuntimeError("Stage-5F smoke output must be new or empty")
    SMOKE_OUTPUT.mkdir(parents=True, exist_ok=True)
    cache, records, pairs = stage5c.load_train()
    engine, v7 = stage5c.make_engine()
    v7.requires_grad_(False).eval()
    payload = stage5a.payload_for_index(
        cache, records, pairs[PAIR_ID]["destroyed"], engine.device)
    sparse = stage5a.sparse_rollout(engine, payload, stage5a.ORACLE_SEED).detach()
    result = optimize_sample(engine, payload, sparse)
    regions = exhaustive_regions(payload)
    sparse_metrics = sample_metrics(
        result["sparse_rgb"], result["target_rgb"],
        result["sparse_rgb"], regions)
    optimized_metrics = sample_metrics(
        result["optimized_rgb"], result["target_rgb"],
        result["sparse_rgb"], regions)
    result_effects = effects(sparse_metrics, optimized_metrics)
    checks = {
        "roi_improvement_at_least_50pct": (
            result_effects["roi_improvement_pct"] >= 50.0),
        "boundary_improvement_at_least_30pct": (
            result_effects["boundary_improvement_pct"] >= 30.0),
        "full_support_improvement_at_least_20pct": (
            result_effects["full_support_improvement_pct"] >= 20.0),
        "gap_target_worsening_at_most_1": (
            result_effects["gap_target_worsening"] <= 1.0),
        "gap_change_from_sparse_at_most_2": (
            result_effects["gap_change_from_sparse_mae"] <= 2.0),
        "outside_target_worsening_at_most_1": (
            result_effects["outside_target_worsening"] <= 1.0),
        "objective_decreased": result["objective_decreased"],
        "positive_first_gradient": result["first_gradient_norm"] > 0.0,
        "all_values_finite": result["all_values_finite"],
        "delta_zero_outside_support": result["maximum_delta_outside"] == 0.0,
        "delta_bounded": result["maximum_delta_inside"] <= stage5c.MAX_DELTA,
        "partition_exhaustive": sum(
            result["partition_pixels"][name]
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
    contact = SMOKE_OUTPUT / "exhaustive_support_smoke_contact.png"
    write_contact(contact, [{
        "scene_id": "v7_t00",
        "target": result["target_rgb"],
        "sparse": result["sparse_rgb"],
        "previous": stage5e_image(),
        "optimized": result["optimized_rgb"],
    }], include_stage5e=True)
    report = {
        "status": (
            "PASS_V8_STAGE5F_EXHAUSTIVE_SUPPORT_SMOKE"
            if passed else "NO_GO_V8_STAGE5F_EXHAUSTIVE_SUPPORT_SMOKE"),
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "scope": "one Train-only per-sample oracle; no learned module",
        "configuration": {
            "pair_id": PAIR_ID,
            "seed": stage5a.ORACLE_SEED,
            "steps": stage5c.FORMAL_STEPS,
            "learning_rate": stage5c.LEARNING_RATE,
            "loss_weights": LOSS_WEIGHTS,
        },
        "metrics": {
            "sparse": sparse_metrics,
            "optimized": optimized_metrics,
        },
        "effects": result_effects,
        "optimization": {
            key: value for key, value in result.items()
            if key not in ("optimized_rgb", "sparse_rgb", "target_rgb")
        },
        "checks": checks,
        "sealed_test_accessed": False,
        "artifacts": {
            "report": str((SMOKE_OUTPUT / "report.json").relative_to(ROOT)),
            "contact": str(contact.relative_to(ROOT)),
        },
        "next_action": (
            "run locked 24-sample formal Stage 5F"
            if passed else "stop; do not scale or retune Stage 5F"),
        "claim_boundary": "single Train oracle only; not learned or deployable",
    }
    (SMOKE_OUTPUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "effects": report["effects"],
        "checks": report["checks"],
        "report": report["artifacts"]["report"],
    }, ensure_ascii=False, indent=2))


def aggregate(rows: list[dict]) -> dict:
    metric_names = tuple(rows[0]["sparse"].keys())
    scenes = {}
    for scene_id in stage5a.TRAIN_SCENES:
        selected = [row for row in rows if row["scene_id"] == scene_id]
        if len(selected) != 4:
            raise RuntimeError(f"unexpected Stage-5F scene count: {scene_id}")
        scenes[scene_id] = {
            condition: {
                metric: stage5a.mean([
                    row[condition][metric] for row in selected])
                for metric in metric_names
            }
            for condition in ("sparse", "optimized")
        }
        scenes[scene_id]["effects"] = effects(
            scenes[scene_id]["sparse"], scenes[scene_id]["optimized"])
    macro = {
        condition: {
            metric: stage5a.mean([
                scenes[scene_id][condition][metric]
                for scene_id in stage5a.TRAIN_SCENES])
            for metric in metric_names
        }
        for condition in ("sparse", "optimized")
    }
    return {
        "scenes": scenes,
        "macro": macro,
        "effects": effects(macro["sparse"], macro["optimized"]),
    }


def run_full() -> None:
    smoke = stage5a.read_json(SMOKE_OUTPUT / "report.json")
    if smoke.get("status") != "PASS_V8_STAGE5F_EXHAUSTIVE_SUPPORT_SMOKE":
        raise RuntimeError("formal Stage 5F requires accepted smoke")
    if FULL_OUTPUT.exists() and any(FULL_OUTPUT.iterdir()):
        raise RuntimeError("Stage-5F formal output must be new or empty")
    FULL_OUTPUT.mkdir(parents=True, exist_ok=True)
    cache, records, pairs = stage5c.load_train()
    engine, v7 = stage5c.make_engine()
    v7.requires_grad_(False).eval()
    pair_ids = [
        f"{scene_id}_{direction}_tick{tick:03d}"
        for scene_id in stage5a.TRAIN_SCENES
        for direction in stage5a.SAMPLE_DIRECTIONS
        for tick in stage5a.SAMPLE_TICKS
    ]
    rows = []
    contacts = []
    optimizations = []
    started = time.perf_counter()
    for offset, pair_id in enumerate(pair_ids):
        payload = stage5a.payload_for_index(
            cache, records, pairs[pair_id]["destroyed"], engine.device)
        sparse = stage5a.sparse_rollout(
            engine, payload, stage5a.ORACLE_SEED + offset).detach()
        result = optimize_sample(engine, payload, sparse)
        regions = exhaustive_regions(payload)
        sparse_metrics = sample_metrics(
            result["sparse_rgb"], result["target_rgb"],
            result["sparse_rgb"], regions)
        optimized_metrics = sample_metrics(
            result["optimized_rgb"], result["target_rgb"],
            result["sparse_rgb"], regions)
        record = payload["record"]
        rows.append({
            "pair_id": pair_id,
            "scene_id": record["scene_id"],
            "direction": record["direction"],
            "tick": int(record["source_tick"]),
            "seed": stage5a.ORACLE_SEED + offset,
            "sparse": sparse_metrics,
            "optimized": optimized_metrics,
            "effects": effects(sparse_metrics, optimized_metrics),
        })
        optimizations.append({
            "pair_id": pair_id,
            **{
                key: value for key, value in result.items()
                if key not in ("optimized_rgb", "sparse_rgb", "target_rgb")
            },
        })
        if record["direction"] == "right" and record["source_tick"] == 288:
            scene_index = stage5a.TRAIN_SCENES.index(record["scene_id"])
            contacts.append({
                "scene_id": record["scene_id"],
                "target": result["target_rgb"],
                "sparse": result["sparse_rgb"],
                "previous": stage5c_scene_image(scene_index),
                "optimized": result["optimized_rgb"],
            })
        if (offset + 1) % 2 == 0:
            print(json.dumps({
                "phase": "exhaustive_support_oracle",
                "completed": offset + 1,
                "total": len(pair_ids),
                "elapsed_seconds": time.perf_counter() - started,
            }), flush=True)
        if (offset + 1) % 4 == 0:
            torch.mps.empty_cache()
    if len(rows) != 24 or len(contacts) != 6:
        raise RuntimeError("Stage-5F formal sample coverage failed")

    aggregate_result = aggregate(rows)
    macro_effects = aggregate_result["effects"]
    scene_effects = {
        scene_id: aggregate_result["scenes"][scene_id]["effects"]
        for scene_id in stage5a.TRAIN_SCENES
    }
    checks = {
        "macro_roi_improvement_at_least_50pct": (
            macro_effects["roi_improvement_pct"] >= 50.0),
        "macro_boundary_improvement_at_least_30pct": (
            macro_effects["boundary_improvement_pct"] >= 30.0),
        "macro_full_support_improvement_at_least_20pct": (
            macro_effects["full_support_improvement_pct"] >= 20.0),
        "macro_gap_target_worsening_at_most_1": (
            macro_effects["gap_target_worsening"] <= 1.0),
        "no_scene_gap_target_worsening_above_3": all(
            value["gap_target_worsening"] <= 3.0
            for value in scene_effects.values()),
        "macro_gap_change_from_sparse_at_most_2": (
            macro_effects["gap_change_from_sparse_mae"] <= 2.0),
        "macro_outside_target_worsening_at_most_1": (
            macro_effects["outside_target_worsening"] <= 1.0),
        "no_scene_outside_target_worsening_above_3": all(
            value["outside_target_worsening"] <= 3.0
            for value in scene_effects.values()),
        "at_least_five_scenes_jointly_pass": sum(
            value["roi_improvement_pct"] > 0.0
            and value["boundary_improvement_pct"] > 0.0
            and value["full_support_improvement_pct"] > 0.0
            and value["gap_target_worsening"] <= 1.0
            for value in scene_effects.values()) >= 5,
        "all_objectives_decreased": all(
            row["objective_decreased"] for row in optimizations),
        "all_values_finite": all(
            row["all_values_finite"] for row in optimizations),
        "all_first_gradients_positive": all(
            row["first_gradient_norm"] > 0.0 for row in optimizations),
        "every_delta_zero_outside": all(
            row["maximum_delta_outside"] == 0.0 for row in optimizations),
        "every_delta_bounded": all(
            row["maximum_delta_inside"] <= stage5c.MAX_DELTA
            for row in optimizations),
        "every_partition_exhaustive": all(
            sum(row["partition_pixels"][name]
                for name in ("roi", "boundary", "gap", "outside"))
            == 360 * 640 for row in optimizations),
        "oasis_frozen": not any(
            parameter.requires_grad for parameter in engine.model.parameters()),
        "vae_frozen": not any(
            parameter.requires_grad for parameter in engine.vae.parameters()),
        "v7_frozen": not any(
            parameter.requires_grad for parameter in v7.parameters()),
        "v7_gate_zero": float(v7.gate.detach().cpu()) == 0.0,
    }
    passed = all(checks.values())
    contact = FULL_OUTPUT / "exhaustive_support_oracle_contact.png"
    write_contact(contact, contacts, include_stage5e=False)
    report = {
        "status": (
            "PASS_V8_STAGE5F_EXHAUSTIVE_SUPPORT_ORACLE"
            if passed else "NO_GO_V8_STAGE5F_EXHAUSTIVE_SUPPORT_ORACLE"),
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "scope": (
            "24 Train-only per-sample exhaustive-support oracles; "
            "not learned or deployable"),
        "configuration": {
            "steps": stage5c.FORMAL_STEPS,
            "learning_rate": stage5c.LEARNING_RATE,
            "max_delta": stage5c.MAX_DELTA,
            "loss_weights": LOSS_WEIGHTS,
        },
        "rows": rows,
        "optimization": optimizations,
        "aggregate": aggregate_result,
        "checks": checks,
        "oasis_frozen": checks["oasis_frozen"],
        "vae_frozen": checks["vae_frozen"],
        "v7_frozen": checks["v7_frozen"],
        "sealed_test_accessed": False,
        "elapsed_seconds": time.perf_counter() - started,
        "artifacts": {
            "report": str((FULL_OUTPUT / "report.json").relative_to(ROOT)),
            "contact": str(contact.relative_to(ROOT)),
        },
        "next_action": (
            "lock multi-sample Train-only distillation of Stage-5F deltas"
            if passed else "do not distill; revise conditioning mechanism"),
        "claim_boundary": (
            "per-sample Train oracle only; not a learned Visual Coupler, "
            "generalization or persistence result"),
    }
    (FULL_OUTPUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "effects": macro_effects,
        "checks": checks,
        "report": report["artifacts"]["report"],
    }, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), required=True)
    args = parser.parse_args()
    if not PROTOCOL.is_file():
        raise FileNotFoundError(PROTOCOL)
    validate_parent()
    if args.mode == "smoke":
        run_smoke()
    else:
        run_full()


if __name__ == "__main__":
    main()
