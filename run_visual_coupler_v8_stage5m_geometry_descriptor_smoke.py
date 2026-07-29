"""Run a locked three-scene geometry-descriptor delta-distillation smoke."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import nn
from torch.nn import functional as F

import run_visual_coupler_v8_stage5a_feasibility as stage5a
import run_visual_coupler_v8_stage5c_decoder_oracle as stage5c
import run_visual_coupler_v8_stage5d_residual_head_smoke as stage5d
import run_visual_coupler_v8_stage5e_oracle_delta_distillation as stage5e


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/visual_coupler_v8_stage5m_geometry_descriptor_smoke"
PROTOCOL = (
    ROOT
    / "research/VISUAL_COUPLER_V8_STAGE5M_GEOMETRY_DESCRIPTOR_SMOKE_2026-07-29.md"
)
PARENT = ROOT / "outputs/visual_coupler_v8_stage5c_decoder_oracle/report.json"
SPLIT = ROOT / "research/phase1_multiscene_split_v1.json"
STAGE2_PLAN = ROOT / "outputs/minecraft_collection_v7_stage2_v7_t00/plan.json"
STAGE3_PLAN = ROOT / "outputs/minecraft_collection_v7_stage3_train/plan.json"
SCENES = ("v7_t00", "v7_t02", "v7_t03")
DIRECTIONS = ("right", "left")
TRAIN_TICK = 288
EVAL_TICK = 318
GEOMETRY_CHANNELS = 8
WIDTH = 32
UPDATES = 384
LEARNING_RATE = 0.02
SEED = 2026072902
REPRODUCTION_TOLERANCE = 1.0e-4
BLOCK_INDEX = {
    "air": 0,
    "grass": 1,
    "dirt": 2,
    "stone": 3,
    "wood": 4,
    "sand": 5,
}


class GeometryDescriptorResidualHead(nn.Module):
    """Strictly local residual conditioned by an authoritative geometry map."""

    def __init__(
            self, channels: int = 16, geometry_channels: int = GEOMETRY_CHANNELS,
            width: int = WIDTH):
        super().__init__()
        self.channels = int(channels)
        self.geometry_channels = int(geometry_channels)
        self.width = int(width)
        self.input = nn.Conv2d(
            self.channels + 1 + self.geometry_channels,
            self.width, 3, padding=1)
        self.context = nn.Conv2d(
            self.width, self.width, 3, padding=1,
            groups=self.width)
        self.output = nn.Conv2d(self.width, self.channels, 1)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(
            self, latent: torch.Tensor, support: torch.Tensor,
            geometry: torch.Tensor) -> torch.Tensor:
        if latent.ndim != 5:
            raise ValueError("latent must be [B,T,C,H,W]")
        if support.shape != (
                latent.shape[0], latent.shape[1],
                latent.shape[3], latent.shape[4]):
            raise ValueError("support must be [B,T,H,W]")
        if geometry.shape != (
                latent.shape[0], latent.shape[1], self.geometry_channels,
                latent.shape[3], latent.shape[4]):
            raise ValueError("geometry map shape mismatch")
        tensors = (latent, support, geometry)
        if any(not torch.isfinite(value).all() for value in tensors):
            raise ValueError("geometry head inputs must be finite")
        if torch.any(support < 0) or torch.any(support > 1):
            raise ValueError("support must be in [0,1]")
        batch, time, channels, height, width = latent.shape
        flat = latent.reshape(batch * time, channels, height, width)
        mask = support.reshape(batch * time, 1, height, width).to(
            device=latent.device, dtype=latent.dtype)
        geometry_flat = geometry.reshape(
            batch * time, self.geometry_channels, height, width).to(
                device=latent.device, dtype=latent.dtype)
        hidden = F.silu(self.input(torch.cat(
            [flat, mask, geometry_flat], dim=1)))
        hidden = F.silu(hidden + self.context(hidden))
        raw = self.output(hidden)
        frame_active = (
            geometry_flat.abs().sum(dim=(1, 2, 3), keepdim=True) > 0
        ).to(dtype=raw.dtype)
        delta = (
            stage5c.MAX_DELTA * torch.tanh(self.gate)
            * torch.tanh(raw) * mask * frame_active)
        return delta.reshape(batch, time, channels, height, width)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def scene_contracts() -> dict[str, dict]:
    split = read_json(SPLIT)
    layouts = {
        row["scene_id"]: row["layout"]
        for row in split["scenes"] if row["scene_id"] in SCENES
    }
    plans = (read_json(STAGE2_PLAN), read_json(STAGE3_PLAN))
    episodes = {
        episode["scene_id"]: episode
        for plan in plans for episode in plan["episodes"]
        if episode["scene_id"] in SCENES
    }
    if set(layouts) != set(SCENES) or set(episodes) != set(SCENES):
        raise RuntimeError("incomplete Stage-5M scene contract")
    return {
        scene_id: {
            "layout": layouts[scene_id],
            "scene_seed": int(episodes[scene_id]["scene_seed"]),
        }
        for scene_id in SCENES
    }


def behind_surface(contract: dict) -> tuple[str, float, bool]:
    layout = contract["layout"]
    parity = contract["scene_seed"] % 2
    if layout in {"open", "side_pillars"}:
        return "air", 0.0, False
    if layout == "low_wall":
        block = "stone" if parity % 3 == 0 else "grass"
        return block, 4.0, True
    if layout == "stripe":
        block = "stone" if parity % 2 == 0 else "dirt"
        return block, 4.0, True
    raise ValueError(f"unsupported locked layout: {layout}")


def geometry_map(payload: dict, contract: dict) -> tuple[torch.Tensor, dict]:
    block, depth, present = behind_surface(contract)
    core = payload["latent_mask"].reshape(1, 1, 18, 32)
    geometry = torch.zeros(
        (1, 1, GEOMETRY_CHANNELS, 18, 32),
        device=core.device, dtype=core.dtype)
    geometry[:, :, BLOCK_INDEX[block]] = core
    geometry[:, :, 6] = core * (depth / 16.0)
    geometry[:, :, 7] = core * float(present)
    return geometry, {
        "layout": contract["layout"],
        "scene_seed_parity": contract["scene_seed"] % 2,
        "behind_block": block,
        "behind_depth_blocks": depth,
        "behind_present": present,
        "nonzero_cells": int(torch.count_nonzero(geometry).cpu()),
    }


def full_pair_order() -> list[str]:
    return [
        f"{scene_id}_{direction}_tick{tick:03d}"
        for scene_id in stage5a.TRAIN_SCENES
        for direction in stage5a.SAMPLE_DIRECTIONS
        for tick in stage5a.SAMPLE_TICKS
    ]


def oracle_seed(pair_id: str) -> int:
    return stage5a.ORACLE_SEED + full_pair_order().index(pair_id)


def support_for(payload: dict) -> torch.Tensor:
    return F.interpolate(
        payload["support_mask"].reshape(1, 1, 9, 16),
        size=(18, 32), mode="nearest").detach()


def build_examples(engine, cache: dict, records: list[dict], pairs: dict,
                   parent: dict) -> tuple[list[dict], dict]:
    contracts = scene_contracts()
    parent_rows = {row["pair_id"]: row for row in parent["rows"]}
    examples = []
    maximum_reproduction_difference = 0.0
    started = time.perf_counter()
    requested = [
        f"{scene_id}_{direction}_tick{tick:03d}"
        for scene_id in SCENES
        for direction in DIRECTIONS
        for tick in (TRAIN_TICK, EVAL_TICK)
    ]
    for offset, pair_id in enumerate(requested):
        index = pairs[pair_id]["destroyed"]
        payload = stage5a.payload_for_index(
            cache, records, index, engine.device)
        seed = oracle_seed(pair_id)
        sparse = stage5a.sparse_rollout(engine, payload, seed).detach()
        oracle_delta, oracle_curve = stage5e.reproduce_oracle_delta(
            engine, payload, sparse)
        with torch.no_grad():
            sparse_rgb = stage5a.decode_rgb(engine, sparse)
            oracle_rgb = stage5a.decode_rgb(engine, sparse + oracle_delta)
        target_rgb = stage5a.load_rgb(payload["target_path"])
        region = stage5a.regions(payload)
        oracle_metrics = stage5a.metrics(oracle_rgb, target_rgb, region)
        recorded = parent_rows[pair_id]["optimized"]
        differences = {
            metric: abs(oracle_metrics[metric] - recorded[metric])
            for metric in ("roi_mae", "boundary_mae", "outside_mae")
        }
        maximum_reproduction_difference = max(
            maximum_reproduction_difference, *differences.values())
        if any(value > REPRODUCTION_TOLERANCE for value in differences.values()):
            raise RuntimeError(
                f"Stage-5C oracle reproduction failed for {pair_id}: {differences}")
        geometry, geometry_audit = geometry_map(
            payload, contracts[payload["record"]["scene_id"]])
        examples.append({
            "pair_id": pair_id,
            "scene_id": payload["record"]["scene_id"],
            "direction": payload["record"]["direction"],
            "tick": int(payload["record"]["source_tick"]),
            "split": (
                "train" if int(payload["record"]["source_tick"]) == TRAIN_TICK
                else "eval"),
            "seed": seed,
            "sparse": sparse.detach(),
            "oracle_delta": oracle_delta.detach(),
            "support": support_for(payload),
            "geometry": geometry.detach(),
            "target_rgb": target_rgb,
            "sparse_rgb": sparse_rgb,
            "oracle_rgb": oracle_rgb,
            "region": region,
            "recorded_oracle_metrics": recorded,
            "oracle_metrics": oracle_metrics,
            "oracle_initial_objective": oracle_curve[0]["objective"],
            "oracle_final_objective": oracle_curve[-1]["objective"],
            "geometry_audit": geometry_audit,
        })
        print(json.dumps({
            "phase": "geometry_oracle_cache",
            "completed": offset + 1,
            "total": len(requested),
            "pair_id": pair_id,
            "geometry": geometry_audit,
            "elapsed_seconds": time.perf_counter() - started,
        }), flush=True)
        if (offset + 1) % 2 == 0:
            torch.mps.empty_cache()
    return examples, {
        "sample_count": len(examples),
        "maximum_oracle_reproduction_difference": (
            maximum_reproduction_difference),
        "elapsed_seconds": time.perf_counter() - started,
    }


def stack(examples: list[dict], key: str) -> torch.Tensor:
    return torch.cat([example[key] for example in examples], dim=0)


def train_head(
        head: nn.Module, examples: list[dict], *, use_geometry: bool
        ) -> tuple[nn.Module, list[dict], float]:
    head.train()
    sparse = stack(examples, "sparse")
    support = stack(examples, "support")
    geometry = stack(examples, "geometry")
    oracle = stack(examples, "oracle_delta")
    optimizer = torch.optim.Adam(
        head.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
    curve = []
    with torch.no_grad():
        prediction = (
            head(sparse, support, geometry)
            if use_geometry else head(sparse, support))
        initial = stage5e.masked_delta_mse(prediction, oracle, support)
    curve.append({"update": 0, "distillation_mse": float(initial.cpu())})
    first_gradient_norm = None
    for update in range(1, UPDATES + 1):
        optimizer.zero_grad(set_to_none=True)
        prediction = (
            head(sparse, support, geometry)
            if use_geometry else head(sparse, support))
        loss = stage5e.masked_delta_mse(prediction, oracle, support)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite Stage-5M loss at {update}")
        loss.backward()
        gradients = [
            parameter.grad.detach().cpu().double().reshape(-1)
            for parameter in head.parameters() if parameter.grad is not None
        ]
        if not gradients or any(not torch.isfinite(value).all()
                                for value in gradients):
            raise RuntimeError(f"invalid Stage-5M gradient at {update}")
        gradient_norm = float(torch.cat(gradients).norm())
        if update == 1:
            first_gradient_norm = gradient_norm
        if not math.isfinite(gradient_norm) or gradient_norm <= 0.0:
            raise RuntimeError(f"non-positive Stage-5M gradient at {update}")
        optimizer.step()
        with torch.no_grad():
            updated = (
                head(sparse, support, geometry)
                if use_geometry else head(sparse, support))
            updated_loss = stage5e.masked_delta_mse(
                updated, oracle, support)
        curve.append({
            "update": update,
            "distillation_mse": float(updated_loss.cpu()),
            "gradient_norm_before_update": gradient_norm,
        })
        if update % 96 == 0:
            print(json.dumps({
                "phase": (
                    "geometry_head_train" if use_geometry
                    else "no_geometry_head_train"),
                "update": update,
                "distillation_mse": curve[-1]["distillation_mse"],
            }), flush=True)
    return head.eval(), curve, float(first_gradient_norm)


def evaluate_head(engine, head: nn.Module, examples: list[dict], *,
                  use_geometry: bool) -> tuple[list[dict], list[np.ndarray]]:
    rows = []
    images = []
    with torch.no_grad():
        for example in examples:
            prediction = (
                head(example["sparse"], example["support"],
                     example["geometry"])
                if use_geometry
                else head(example["sparse"], example["support"]))
            rgb = stage5a.decode_rgb(
                engine, example["sparse"] + prediction)
            metrics = stage5a.metrics(
                rgb, example["target_rgb"], example["region"])
            delta_mse = float(stage5e.masked_delta_mse(
                prediction, example["oracle_delta"],
                example["support"]).cpu())
            rows.append({
                "pair_id": example["pair_id"],
                "scene_id": example["scene_id"],
                "direction": example["direction"],
                "tick": example["tick"],
                "metrics": metrics,
                "delta_mse": delta_mse,
            })
            images.append(rgb)
    return rows, images


def aggregate(rows: list[dict]) -> dict:
    names = ("roi_mae", "boundary_mae", "outside_mae")
    macro = {
        name: stage5a.mean([row["metrics"][name] for row in rows])
        for name in names
    }
    macro["delta_mse"] = stage5a.mean([row["delta_mse"] for row in rows])
    by_scene = {}
    for scene_id in SCENES:
        selected = [row for row in rows if row["scene_id"] == scene_id]
        by_scene[scene_id] = {
            name: stage5a.mean([row["metrics"][name] for row in selected])
            for name in names
        }
        by_scene[scene_id]["delta_mse"] = stage5a.mean(
            [row["delta_mse"] for row in selected])
    return {"macro": macro, "by_scene": by_scene}


def baseline_rows(examples: list[dict], kind: str) -> list[dict]:
    rows = []
    for example in examples:
        rgb = example[f"{kind}_rgb"]
        rows.append({
            "pair_id": example["pair_id"],
            "scene_id": example["scene_id"],
            "direction": example["direction"],
            "tick": example["tick"],
            "metrics": stage5a.metrics(
                rgb, example["target_rgb"], example["region"]),
            "delta_mse": (
                float(stage5e.masked_delta_mse(
                    torch.zeros_like(example["oracle_delta"]),
                    example["oracle_delta"], example["support"]).cpu())
                if kind == "sparse" else 0.0),
        })
    return rows


def write_contact(path: Path, examples: list[dict], no_geometry_images: list[np.ndarray],
                  geometry_images: list[np.ndarray]) -> None:
    width, height, header = 640, 360, 44
    columns = 5
    canvas = Image.new(
        "RGB", (columns * width, len(examples) * (height + header)),
        (242, 244, 248))
    try:
        font = ImageFont.truetype(
            "/System/Library/Fonts/Supplemental/Arial.ttf", 17)
    except OSError:
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(canvas)
    for row, (example, no_geometry, geometry) in enumerate(zip(
            examples, no_geometry_images, geometry_images)):
        values = (
            ("destroyed Train GT", example["target_rgb"]),
            ("Sparse", example["sparse_rgb"]),
            ("Stage-5C oracle", example["oracle_rgb"]),
            ("no-geometry head", no_geometry),
            ("geometry descriptor head", geometry),
        )
        y = row * (height + header)
        for column, (label, image) in enumerate(values):
            x = column * width
            canvas.paste(Image.fromarray(image), (x, y + header))
            draw.text(
                (x + 8, y + 12),
                f"{example['pair_id']} | {label}",
                font=font, fill=(25, 32, 44))
    canvas.save(path)


def main() -> None:
    if not PROTOCOL.is_file():
        raise FileNotFoundError(PROTOCOL)
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise RuntimeError("Stage-5M output must be new or empty")
    parent = read_json(PARENT)
    if parent.get("status") != "PASS_V8_STAGE5C_DECODER_ORACLE":
        raise RuntimeError("Stage 5M requires the accepted Stage-5C oracle")

    torch.manual_seed(SEED)
    torch.mps.manual_seed(SEED)
    cache, records, pairs = stage5c.load_train()
    engine, v7 = stage5c.make_engine()
    v7.requires_grad_(False).eval()
    examples, cache_audit = build_examples(
        engine, cache, records, pairs, parent)
    train_examples = [value for value in examples if value["split"] == "train"]
    eval_examples = [value for value in examples if value["split"] == "eval"]
    if len(train_examples) != 6 or len(eval_examples) != 6:
        raise RuntimeError("Stage-5M split size changed")

    torch.manual_seed(SEED)
    no_geometry = stage5d.DecoderAwareLocalResidualHead(
        width=WIDTH).to(engine.device)
    no_geometry, no_geometry_curve, no_geometry_first_gradient = train_head(
        no_geometry, train_examples, use_geometry=False)
    torch.manual_seed(SEED)
    geometry = GeometryDescriptorResidualHead(width=WIDTH).to(engine.device)
    geometry_parameters = sum(parameter.numel() for parameter in geometry.parameters())
    no_geometry_parameters = sum(
        parameter.numel() for parameter in no_geometry.parameters())
    v7_parameters = sum(parameter.numel() for parameter in v7.parameters())

    zero_support = torch.zeros_like(train_examples[0]["support"])
    zero_geometry = torch.zeros_like(train_examples[0]["geometry"])
    with torch.no_grad():
        pre_zero_gate = torch.equal(
            geometry(train_examples[0]["sparse"],
                     train_examples[0]["support"],
                     train_examples[0]["geometry"]),
            torch.zeros_like(train_examples[0]["sparse"]))
        geometry.gate.fill_(0.5)
        pre_zero_support = torch.equal(
            geometry(train_examples[0]["sparse"], zero_support,
                     train_examples[0]["geometry"]),
            torch.zeros_like(train_examples[0]["sparse"]))
        pre_zero_geometry = torch.equal(
            geometry(train_examples[0]["sparse"],
                     train_examples[0]["support"], zero_geometry),
            torch.zeros_like(train_examples[0]["sparse"]))
        geometry.gate.zero_()
    geometry, geometry_curve, geometry_first_gradient = train_head(
        geometry, train_examples, use_geometry=True)

    no_geometry_rows, no_geometry_images = evaluate_head(
        engine, no_geometry, eval_examples, use_geometry=False)
    geometry_rows, geometry_images = evaluate_head(
        engine, geometry, eval_examples, use_geometry=True)
    sparse_rows = baseline_rows(eval_examples, "sparse")
    oracle_rows = baseline_rows(eval_examples, "oracle")
    aggregates = {
        "sparse": aggregate(sparse_rows),
        "oracle": aggregate(oracle_rows),
        "no_geometry": aggregate(no_geometry_rows),
        "geometry": aggregate(geometry_rows),
    }
    sparse_macro = aggregates["sparse"]["macro"]
    geometry_macro = aggregates["geometry"]["macro"]
    no_geometry_macro = aggregates["no_geometry"]["macro"]
    roi_gain = stage5a.relative_improvement(
        sparse_macro["roi_mae"], geometry_macro["roi_mae"])
    boundary_gain = stage5a.relative_improvement(
        sparse_macro["boundary_mae"], geometry_macro["boundary_mae"])
    outside_worsening = (
        geometry_macro["outside_mae"] - sparse_macro["outside_mae"])
    wall_geometry_roi = stage5a.mean([
        aggregates["geometry"]["by_scene"][scene]["roi_mae"]
        for scene in ("v7_t02", "v7_t03")])
    wall_no_geometry_roi = stage5a.mean([
        aggregates["no_geometry"]["by_scene"][scene]["roi_mae"]
        for scene in ("v7_t02", "v7_t03")])
    wall_advantage = stage5a.relative_improvement(
        wall_no_geometry_roi, wall_geometry_roi)
    scene_roi_gains = {
        scene: stage5a.relative_improvement(
            aggregates["sparse"]["by_scene"][scene]["roi_mae"],
            aggregates["geometry"]["by_scene"][scene]["roi_mae"])
        for scene in SCENES
    }
    train_mse_reduction = stage5a.relative_improvement(
        geometry_curve[0]["distillation_mse"],
        geometry_curve[-1]["distillation_mse"])

    with torch.no_grad():
        trained_gate = geometry.gate.detach().clone()
        geometry.gate.zero_()
        post_zero_gate = torch.equal(
            geometry(eval_examples[0]["sparse"],
                     eval_examples[0]["support"],
                     eval_examples[0]["geometry"]),
            torch.zeros_like(eval_examples[0]["sparse"]))
        geometry.gate.copy_(trained_gate)
        post_zero_support = torch.equal(
            geometry(eval_examples[0]["sparse"], zero_support,
                     eval_examples[0]["geometry"]),
            torch.zeros_like(eval_examples[0]["sparse"]))
        post_zero_geometry = torch.equal(
            geometry(eval_examples[0]["sparse"],
                     eval_examples[0]["support"], zero_geometry),
            torch.zeros_like(eval_examples[0]["sparse"]))
        eval_delta = geometry(
            stack(eval_examples, "sparse"),
            stack(eval_examples, "support"),
            stack(eval_examples, "geometry"))
        maximum_delta = float(eval_delta.abs().max().cpu())
        maximum_outside = float((
            eval_delta * (1.0 - stack(eval_examples, "support")[:, :, None])
        ).abs().max().cpu())

    all_curve_finite = all(
        math.isfinite(value)
        for curve in (no_geometry_curve, geometry_curve)
        for row in curve for value in row.values()
        if isinstance(value, float))
    combined_parameters = v7_parameters + geometry_parameters
    checks = {
        "eval_roi_improvement_at_least_20pct": roi_gain >= 20.0,
        "eval_boundary_improvement_at_least_10pct": boundary_gain >= 10.0,
        "eval_outside_worsening_at_most_1": outside_worsening <= 1.0,
        "t02_roi_improvement_at_least_10pct": scene_roi_gains["v7_t02"] >= 10.0,
        "t03_roi_improvement_at_least_10pct": scene_roi_gains["v7_t03"] >= 10.0,
        "wall_roi_at_least_5pct_better_than_no_geometry": wall_advantage >= 5.0,
        "train_delta_mse_reduction_at_least_50pct": train_mse_reduction >= 50.0,
        "oracle_reproduced_within_1e_4": (
            cache_audit["maximum_oracle_reproduction_difference"]
            <= REPRODUCTION_TOLERANCE),
        "positive_first_gradients": (
            no_geometry_first_gradient > 0.0 and geometry_first_gradient > 0.0),
        "all_values_finite": all_curve_finite,
        "pre_zero_gate_neutral": pre_zero_gate,
        "pre_zero_support_neutral": pre_zero_support,
        "pre_zero_geometry_neutral": pre_zero_geometry,
        "post_zero_gate_neutral": post_zero_gate,
        "post_zero_support_neutral": post_zero_support,
        "post_zero_geometry_neutral": post_zero_geometry,
        "delta_zero_outside_support": maximum_outside == 0.0,
        "delta_bounded": maximum_delta <= stage5c.MAX_DELTA,
        "oasis_frozen": not any(
            parameter.requires_grad for parameter in engine.model.parameters()),
        "vae_frozen": not any(
            parameter.requires_grad for parameter in engine.vae.parameters()),
        "v7_frozen": not any(parameter.requires_grad for parameter in v7.parameters()),
        "v7_gate_zero": float(v7.gate.detach().cpu()) == 0.0,
        "combined_parameters_below_one_million": combined_parameters < 1_000_000,
    }
    passed = all(checks.values())
    OUTPUT.mkdir(parents=True, exist_ok=False)
    contact = OUTPUT / "geometry_descriptor_eval_contact.png"
    write_contact(
        contact, eval_examples, no_geometry_images, geometry_images)
    checkpoint = OUTPUT / "geometry_descriptor_head.pt"
    torch.save({
        "format": "visual_coupler_v8_stage5m_geometry_descriptor_head",
        "geometry_channels": GEOMETRY_CHANNELS,
        "width": WIDTH,
        "max_delta": stage5c.MAX_DELTA,
        "state_dict": geometry.state_dict(),
    }, checkpoint)
    report = {
        "status": (
            "PASS_V8_STAGE5M_GEOMETRY_DESCRIPTOR_SMOKE"
            if passed else "NO_GO_V8_STAGE5M_GEOMETRY_DESCRIPTOR_SMOKE"),
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "scope": (
            "three Train scenes; tick288 optimization and tick318 intra-scene evaluation; no Dev/Test"),
        "configuration": {
            "scenes": SCENES,
            "directions": DIRECTIONS,
            "train_tick": TRAIN_TICK,
            "eval_tick": EVAL_TICK,
            "updates": UPDATES,
            "learning_rate": LEARNING_RATE,
            "geometry_channels": GEOMETRY_CHANNELS,
            "width": WIDTH,
            "seed": SEED,
        },
        "parameters": {
            "no_geometry_head": no_geometry_parameters,
            "geometry_head": geometry_parameters,
            "v7_visual_coupler": v7_parameters,
            "combined_geometry_path": combined_parameters,
        },
        "cache_audit": cache_audit,
        "examples": [{
            "pair_id": value["pair_id"],
            "scene_id": value["scene_id"],
            "direction": value["direction"],
            "tick": value["tick"],
            "split": value["split"],
            "seed": value["seed"],
            "geometry": value["geometry_audit"],
            "oracle_initial_objective": value["oracle_initial_objective"],
            "oracle_final_objective": value["oracle_final_objective"],
        } for value in examples],
        "evaluation": {
            "aggregates": aggregates,
            "no_geometry_rows": no_geometry_rows,
            "geometry_rows": geometry_rows,
            "effects": {
                "geometry_roi_improvement_vs_sparse_pct": roi_gain,
                "geometry_boundary_improvement_vs_sparse_pct": boundary_gain,
                "geometry_outside_worsening_vs_sparse": outside_worsening,
                "wall_geometry_roi_mae": wall_geometry_roi,
                "wall_no_geometry_roi_mae": wall_no_geometry_roi,
                "wall_geometry_advantage_pct": wall_advantage,
                "scene_geometry_roi_improvement_pct": scene_roi_gains,
                "geometry_train_mse_reduction_pct": train_mse_reduction,
                "maximum_delta": maximum_delta,
                "maximum_delta_outside_support": maximum_outside,
                "trained_gate": float(trained_gate.cpu()),
            },
        },
        "curves": {
            "no_geometry": no_geometry_curve,
            "geometry": geometry_curve,
        },
        "checks": checks,
        "sealed_test_accessed": False,
        "artifacts": {
            "report": str((OUTPUT / "report.json").relative_to(ROOT)),
            "contact": str(contact.relative_to(ROOT)),
            "checkpoint": str(checkpoint.relative_to(ROOT)),
        },
        "next_action": (
            "design target-centred voxel projection and minimum recollection"
            if passed else
            "do not expand collection; descriptor or residual mechanism is insufficient"),
        "claim_boundary": (
            "Train intra-scene geometry-descriptor smoke only; no scene-generalization claim"),
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "parameters": report["parameters"],
        "effects": report["evaluation"]["effects"],
        "checks": checks,
        "artifacts": report["artifacts"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
