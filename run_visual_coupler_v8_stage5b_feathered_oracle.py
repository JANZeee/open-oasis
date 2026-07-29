"""Run the locked Train-only v8 Stage-5B feathered-support oracle."""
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
from oasis_engine import OasisEngine
from spatial_state_adapter import (
    GeometryBoundedSceneConditionedVisualCoupler,
)


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/visual_coupler_v8_stage5b_feathered_oracle"
PARENT = ROOT / "outputs/visual_coupler_v8_stage5a_feasibility/report.json"
PROTOCOL = (
    ROOT
    / "research/VISUAL_COUPLER_V8_STAGE5B_FEATHERED_SUPPORT_ORACLE_2026-07-29.md"
)


def condition_metrics(
        prediction: np.ndarray, target: np.ndarray,
        region: dict[str, np.ndarray]) -> dict[str, float]:
    return stage5a.metrics(prediction, target, region)


def aggregate(rows: list[dict]) -> dict:
    conditions = ("sparse", "hard", "feather")
    metrics = ("roi_mae", "boundary_mae", "outside_mae")
    scenes = {}
    for scene_id in stage5a.TRAIN_SCENES:
        selected = [row for row in rows if row["scene_id"] == scene_id]
        if len(selected) != 4:
            raise RuntimeError(f"unexpected Stage-5B scene count: {scene_id}")
        scenes[scene_id] = {
            condition: {
                metric: stage5a.mean([
                    row[condition][metric] for row in selected])
                for metric in metrics
            }
            for condition in conditions
        }
    macro = {
        condition: {
            metric: stage5a.mean([
                scenes[scene_id][condition][metric]
                for scene_id in stage5a.TRAIN_SCENES])
            for metric in metrics
        }
        for condition in conditions
    }
    scene_effects = {}
    for scene_id in stage5a.TRAIN_SCENES:
        sparse = scenes[scene_id]["sparse"]
        feather = scenes[scene_id]["feather"]
        scene_effects[scene_id] = {
            "roi_relative_improvement_pct": stage5a.relative_improvement(
                sparse["roi_mae"], feather["roi_mae"]),
            "boundary_relative_improvement_pct": stage5a.relative_improvement(
                sparse["boundary_mae"], feather["boundary_mae"]),
            "outside_worsening": (
                feather["outside_mae"] - sparse["outside_mae"]),
        }
    hard_roi_gain = stage5a.relative_improvement(
        macro["sparse"]["roi_mae"], macro["hard"]["roi_mae"])
    feather_roi_gain = stage5a.relative_improvement(
        macro["sparse"]["roi_mae"], macro["feather"]["roi_mae"])
    effects = {
        "roi_relative_improvement_vs_sparse_pct": feather_roi_gain,
        "boundary_relative_improvement_vs_sparse_pct": (
            stage5a.relative_improvement(
                macro["sparse"]["boundary_mae"],
                macro["feather"]["boundary_mae"])),
        "outside_worsening_vs_sparse": (
            macro["feather"]["outside_mae"]
            - macro["sparse"]["outside_mae"]),
        "hard_roi_gain_pct": hard_roi_gain,
        "retained_hard_roi_gain_fraction": (
            feather_roi_gain / max(hard_roi_gain, 1.0e-12)),
        "boundary_relative_improvement_vs_hard_pct": (
            stage5a.relative_improvement(
                macro["hard"]["boundary_mae"],
                macro["feather"]["boundary_mae"])),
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
        "hard support oracle", "two-cell feather oracle")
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
            sample["hard"], sample["feather"])
        for column, (label, image) in enumerate(zip(labels, images)):
            x = column * width
            canvas.paste(Image.fromarray(image), (x, y + header))
            draw.text(
                (x + 8, y + 12), f"{sample['scene_id']} | {label}",
                font=font, fill=(25, 32, 44))
    canvas.save(path)


def main() -> None:
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise RuntimeError("Stage 5B output must be new or empty")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not PROTOCOL.is_file():
        raise FileNotFoundError(PROTOCOL)
    parent = stage5a.read_json(PARENT)
    if parent.get("status") != "NO_GO_V8_STAGE5A_FEASIBILITY":
        raise RuntimeError("Stage 5B parent result changed")
    train_report = stage5a.read_json(
        stage5a.TRAIN_SOURCE / "report.json")
    if train_report.get("status") != "PASS_V7_TRAIN_CACHE":
        raise RuntimeError("unaccepted Train cache")
    records = stage5a.read_jsonl(
        stage5a.TRAIN_SOURCE / "train_manifest.jsonl")
    if (
            len(records) != 384
            or any(
                row["split"] != "train"
                or row["scene_id"].startswith(("v7_d", "v7_x"))
                for row in records)):
        raise RuntimeError("Stage 5B Train-only boundary failed")
    cache = torch.load(
        stage5a.TRAIN_SOURCE / "train_cache.pt",
        map_location="cpu", weights_only=True)
    pairs = stage5a.pair_index(records)
    pair_ids = [
        f"{scene_id}_{direction}_tick{tick:03d}"
        for scene_id in stage5a.TRAIN_SCENES
        for direction in stage5a.SAMPLE_DIRECTIONS
        for tick in stage5a.SAMPLE_TICKS
    ]
    if len(pair_ids) != 24 or any(pair_id not in pairs for pair_id in pair_ids):
        raise RuntimeError("locked Stage-5B sample set is incomplete")
    if not torch.backends.mps.is_available():
        raise RuntimeError("Stage 5B requires MPS")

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
        raise RuntimeError("wrong disabled v7 module in Stage 5B")
    with torch.no_grad():
        adapter.gate.zero_()

    rows = []
    samples = []
    alpha_stats = []
    started = time.perf_counter()
    for offset, pair_id in enumerate(pair_ids):
        index = pairs[pair_id]["destroyed"]
        payload = stage5a.payload_for_index(
            cache, records, index, engine.device)
        sparse = stage5a.sparse_rollout(
            engine, payload, stage5a.ORACLE_SEED + offset)
        support = F.interpolate(
            payload["support_mask"].reshape(1, 1, 9, 16),
            size=(18, 32), mode="nearest")
        latent_mask = payload["latent_mask"].reshape(1, 1, 18, 32)
        dilated_one = F.max_pool2d(
            latent_mask, kernel_size=3, stride=1, padding=1)
        dilated_two = F.max_pool2d(
            dilated_one, kernel_size=3, stride=1, padding=1)
        ring_one = (dilated_one - latent_mask).clamp(0.0, 1.0)
        ring_two = (dilated_two - dilated_one).clamp(0.0, 1.0)
        alpha = (
            latent_mask
            + (2.0 / 3.0) * ring_one
            + (1.0 / 3.0) * ring_two
        ).clamp(0.0, 1.0) * support
        if (
                not torch.isfinite(alpha).all()
                or torch.any(alpha < 0.0)
                or torch.any(alpha > 1.0)
                or torch.any(alpha > support + 1.0e-6)):
            raise RuntimeError("invalid feather alpha")
        hard = sparse + support[:, :, None] * (payload["target"] - sparse)
        feather = sparse + alpha[:, :, None] * (payload["target"] - sparse)
        sparse_rgb = stage5a.decode_rgb(engine, sparse)
        hard_rgb = stage5a.decode_rgb(engine, hard)
        feather_rgb = stage5a.decode_rgb(engine, feather)
        target_rgb = stage5a.load_rgb(payload["target_path"])
        region = stage5a.regions(payload)
        row = {
            "pair_id": pair_id,
            "scene_id": payload["record"]["scene_id"],
            "direction": payload["record"]["direction"],
            "tick": int(payload["record"]["source_tick"]),
            "seed": stage5a.ORACLE_SEED + offset,
            "sparse": condition_metrics(sparse_rgb, target_rgb, region),
            "hard": condition_metrics(hard_rgb, target_rgb, region),
            "feather": condition_metrics(feather_rgb, target_rgb, region),
        }
        rows.append(row)
        alpha_stats.append({
            "pair_id": pair_id,
            "nonzero_fraction": float((alpha > 0).float().mean().cpu()),
            "mean": float(alpha.mean().cpu()),
            "maximum": float(alpha.max().cpu()),
        })
        if (
                payload["record"]["direction"] == "right"
                and payload["record"]["source_tick"] == 288):
            samples.append({
                "scene_id": payload["record"]["scene_id"],
                "prompt": stage5a.load_rgb(payload["prompt"]),
                "target": target_rgb,
                "sparse": sparse_rgb,
                "hard": hard_rgb,
                "feather": feather_rgb,
            })
        if (offset + 1) % 4 == 0:
            print(json.dumps({
                "phase": "feather_oracle",
                "completed": offset + 1,
                "total": len(pair_ids),
                "elapsed_seconds": time.perf_counter() - started,
            }), flush=True)
    if len(samples) != 6:
        raise RuntimeError("Stage-5B contact sample coverage failed")

    result = aggregate(rows)
    parent_hard = parent["train_only_oracle"]["aggregate"]["macro"]["oracle"]
    hard_reproduction = {
        metric: abs(result["macro"]["hard"][metric] - parent_hard[metric])
        for metric in ("roi_mae", "boundary_mae", "outside_mae")
    }
    hard_reproduced = all(value <= 1.0e-4 for value in hard_reproduction.values())
    effects = result["effects"]
    checks = {
        "roi_improvement_vs_sparse_at_least_20pct": (
            effects["roi_relative_improvement_vs_sparse_pct"] >= 20.0),
        "boundary_improvement_vs_sparse_at_least_3pct": (
            effects["boundary_relative_improvement_vs_sparse_pct"] >= 3.0),
        "retains_at_least_75pct_hard_roi_gain": (
            effects["retained_hard_roi_gain_fraction"] >= 0.75),
        "boundary_improvement_vs_hard_at_least_5pct": (
            effects["boundary_relative_improvement_vs_hard_pct"] >= 5.0),
        "at_least_four_scenes_improve_roi_and_boundary": sum(
            value["roi_relative_improvement_pct"] > 0.0
            and value["boundary_relative_improvement_pct"] > 0.0
            for value in result["scene_effects"].values()) >= 4,
        "macro_outside_worsening_at_most_2": (
            effects["outside_worsening_vs_sparse"] <= 2.0),
        "no_scene_outside_worsening_above_5": all(
            value["outside_worsening"] <= 5.0
            for value in result["scene_effects"].values()),
        "all_values_finite": all(
            math.isfinite(value)
            for row in rows
            for condition in ("sparse", "hard", "feather")
            for value in row[condition].values()),
        "hard_support_reproduced_within_1e_4": hard_reproduced,
    }
    passed = all(checks.values())
    contact = OUTPUT / "feathered_oracle_contact.png"
    write_contact(contact, samples)
    final = {
        "status": (
            "PASS_V8_STAGE5B_FEATHERED_ORACLE"
            if passed else "NO_GO_V8_STAGE5B_FEATHERED_ORACLE"),
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "scope": (
            "24 destroyed Train-only views; deterministic oracle; "
            "no optimizer update and no Dev/Test access"),
        "alpha_profile": {
            "core": "existing fractional latent mask",
            "ring_one_weight": 2.0 / 3.0,
            "ring_two_weight": 1.0 / 3.0,
            "clipped_to_declared_support": True,
            "rows": alpha_stats,
        },
        "rows": rows,
        "aggregate": result,
        "checks": checks,
        "hard_reproduction_absolute_difference": hard_reproduction,
        "v7_gate_zero": float(adapter.gate.detach().cpu()) == 0.0,
        "oasis_frozen": not any(
            parameter.requires_grad for parameter in engine.model.parameters()),
        "vae_frozen": not any(
            parameter.requires_grad for parameter in engine.vae.parameters()),
        "sealed_test_accessed": False,
        "elapsed_seconds": time.perf_counter() - started,
        "artifacts": {
            "report": str((OUTPUT / "report.json").relative_to(ROOT)),
            "contact": str(contact.relative_to(ROOT)),
        },
        "next_action": (
            "implement one minimal Train-only zero-gated residual smoke"
            if passed
            else "do not train residual head; revisit blend domain or decoder boundary"),
        "claim_boundary": (
            "non-deployable target-latent oracle only; not learned quality, "
            "transfer, rollout or object memory"),
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(final, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "status": final["status"],
        "effects": effects,
        "checks": checks,
        "report": final["artifacts"]["report"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
