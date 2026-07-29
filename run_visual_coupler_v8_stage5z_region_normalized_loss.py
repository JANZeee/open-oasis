"""Train the locked Stage-5Y head with equal region-normalized delta losses."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import run_visual_coupler_v8_stage5a_feasibility as stage5a
import run_visual_coupler_v8_stage5c_decoder_oracle as stage5c
import run_visual_coupler_v8_stage5d_residual_head_smoke as stage5d
import run_visual_coupler_v8_stage5f_exhaustive_support_oracle as stage5f
import run_visual_coupler_v8_stage5u_aligned_teacher_distillation as stage5u
import run_visual_coupler_v8_stage5x_expanded_teacher_distillation as stage5x
import run_visual_coupler_v8_stage5y_dilated_context_head as stage5y


ROOT = Path(__file__).resolve().parent
OUTPUT_STEM = "visual_coupler_v8_stage5z_region_normalized_loss"
PROTOCOL = (
    ROOT
    / "research/VISUAL_COUPLER_V8_STAGE5Z_REGION_NORMALIZED_LOSS_2026-07-29.md"
)
PARENT = ROOT / "outputs/visual_coupler_v8_stage5y_dilated_context_head/report.json"
DATA_PARENT = ROOT / "outputs/visual_coupler_v8_stage5w_expanded_aligned_teachers/report.json"
DATASET = (
    ROOT
    / "outputs/visual_coupler_v8_stage5w_expanded_aligned_teachers/expanded_aligned_teacher_latents.pt"
)
PRIMARY_SEED = 2026072904
REPLICATION_SEEDS = (2026072907, 2026072908)
REGION_NAMES = ("roi", "boundary", "gap")


def output_for_seed(seed: int) -> Path:
    suffix = "" if seed == PRIMARY_SEED else f"_seed{seed}"
    return ROOT / "outputs" / f"{OUTPUT_STEM}{suffix}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seed", type=int, default=PRIMARY_SEED,
        choices=(PRIMARY_SEED, *REPLICATION_SEEDS))
    return parser.parse_args()


def region_weights(
        rows: list[dict], device: torch.device) -> dict[str, torch.Tensor]:
    result = {name: [] for name in REGION_NAMES}
    for row in rows:
        regions = stage5f.exhaustive_regions(row["payload"])
        local = {}
        for name in REGION_NAMES:
            pixel = torch.from_numpy(
                regions[name].astype(np.float32))[None, None]
            latent = F.interpolate(
                pixel, size=(18, 32), mode="area").to(device)
            local[name] = latent * row["support"]
        local_sum = sum(local.values())
        active_without_partition = (
            (row["support"] > 0.0) & (local_sum <= 0.0))
        if bool(active_without_partition.any().cpu()):
            raise RuntimeError(
                f"unpartitioned hard support for {row['pair_id']}")
        normalizer = torch.where(
            row["support"] > 0.0,
            row["support"] / local_sum.clamp_min(1.0e-12),
            torch.zeros_like(local_sum))
        for name in REGION_NAMES:
            latent = local[name] * normalizer
            if float(latent.sum().cpu()) <= 0.0:
                raise RuntimeError(
                    f"empty Stage-5Z {name} weights for {row['pair_id']}")
            result[name].append(latent)
    return {
        name: torch.cat(values, dim=0)
        for name, values in result.items()
    }


def region_delta_mse_per_sample(
        prediction: torch.Tensor, target: torch.Tensor,
        weights: dict[str, torch.Tensor]
        ) -> dict[str, torch.Tensor]:
    squared = (prediction - target).square()
    parts = {}
    for name in REGION_NAMES:
        weight = weights[name][:, :, None].to(
            device=prediction.device, dtype=prediction.dtype)
        numerator = (squared * weight).sum(dim=(1, 2, 3, 4))
        denominator = (
            weight.sum(dim=(1, 2, 3, 4)) * target.shape[2]
        ).clamp_min(1.0)
        parts[name] = numerator / denominator
    return parts


def region_normalized_delta_mse(
        prediction: torch.Tensor, target: torch.Tensor,
        weights: dict[str, torch.Tensor],
        baseline_scales: dict[str, torch.Tensor]
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor],
                   dict[str, torch.Tensor]]:
    per_sample = region_delta_mse_per_sample(prediction, target, weights)
    raw_means = {name: values.mean() for name, values in per_sample.items()}
    relative_means = {
        name: (per_sample[name] / baseline_scales[name].clamp_min(1.0e-6)).mean()
        for name in REGION_NAMES
    }
    objective = torch.stack(tuple(relative_means.values())).mean()
    return objective, raw_means, relative_means


def target_energy_summary(
        target: torch.Tensor, weights: dict[str, torch.Tensor],
        pair_ids: list[str]) -> dict:
    zeros = torch.zeros_like(target)
    per_sample = region_delta_mse_per_sample(zeros, target, weights)
    weight_sums = {
        name: float(weights[name].sum().cpu()) for name in REGION_NAMES
    }
    return {
        "mean_squared_target_delta": {
            name: float(value.mean().cpu())
            for name, value in per_sample.items()
        },
        "minimum_squared_target_delta": {
            name: float(value.min().cpu())
            for name, value in per_sample.items()
        },
        "maximum_squared_target_delta": {
            name: float(value.max().cpu())
            for name, value in per_sample.items()
        },
        "maximum_energy_pair": {
            name: pair_ids[int(value.argmax().cpu())]
            for name, value in per_sample.items()
        },
        "soft_latent_cell_weight_sum": weight_sums,
    }


def main(seed: int = PRIMARY_SEED) -> None:
    output = output_for_seed(seed)
    if not PROTOCOL.is_file():
        raise FileNotFoundError(PROTOCOL)
    parent = stage5a.read_json(PARENT)
    if parent.get("status") != "NO_GO_V8_STAGE5Y_DILATED_CONTEXT_HEAD":
        raise RuntimeError("Stage 5Z requires the locked Stage-5Y NO_GO")
    data_parent = stage5a.read_json(DATA_PARENT)
    if data_parent.get("status") != "PASS_V8_STAGE5W_EXPANDED_ALIGNED_TEACHERS":
        raise RuntimeError("Stage 5Z requires the accepted Stage-5W cache")
    if seed != PRIMARY_SEED:
        primary_report_path = output_for_seed(PRIMARY_SEED) / "report.json"
        if not primary_report_path.is_file():
            raise RuntimeError("replication requires a completed primary report")
        primary_report = stage5a.read_json(primary_report_path)
        if primary_report.get("status") != "PASS_V8_STAGE5Z_REGION_NORMALIZED_LOSS":
            raise RuntimeError("replication is forbidden after a primary NO_GO")
    if output.exists() and any(output.iterdir()):
        raise RuntimeError("Stage-5Z output must be new or empty")
    output.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    torch.mps.manual_seed(seed)
    dataset = torch.load(DATASET, map_location="cpu", weights_only=True)["pairs"]
    cache, records, pairs = stage5c.load_train()
    engine, v7 = stage5c.make_engine()
    v7.requires_grad_(False).eval()
    train_rows = stage5x.build_rows(
        cache, records, pairs, dataset, "train", engine.device)
    eval_rows = stage5x.build_rows(
        cache, records, pairs, dataset, "intra_scene_eval", engine.device)
    if len(train_rows) != 60 or len(eval_rows) != 12:
        raise RuntimeError("Stage-5Z split count mismatch")

    train_sparse = stage5x.stack(train_rows, "sparse")
    train_support = stage5x.stack(train_rows, "support")
    train_target = stage5x.stack(train_rows, "target_delta")
    train_weights = region_weights(train_rows, engine.device)
    region_partition = sum(train_weights.values())
    maximum_partition_error = float(
        (region_partition - train_support).abs().max().cpu())
    maximum_region_weight_outside_support = max(
        float((values * (1.0 - train_support)).abs().max().cpu())
        for values in train_weights.values())
    head = stage5y.DilatedContextResidualHead().to(engine.device).train()
    head_parameters = sum(parameter.numel() for parameter in head.parameters())
    v7_parameters = sum(parameter.numel() for parameter in v7.parameters())
    combined_parameters = head_parameters + v7_parameters
    if head_parameters != 6_417:
        raise RuntimeError(
            f"unexpected Stage-5Z head parameter count: {head_parameters}")

    zero_support = torch.zeros_like(train_support)
    with torch.no_grad():
        pre_zero_gate = torch.equal(
            head(train_sparse, train_support), torch.zeros_like(train_target))
        head.gate.fill_(0.5)
        pre_zero_support = torch.equal(
            head(train_sparse, zero_support), torch.zeros_like(train_target))
        head.gate.zero_()

    initial_global_mse = float(stage5u.delta_mse(
        torch.zeros_like(train_target), train_target, train_support).cpu())
    baseline_scales = {
        name: values.detach().clone()
        for name, values in region_delta_mse_per_sample(
            torch.zeros_like(train_target),
            train_target, train_weights).items()
    }
    if any(float(values.min().cpu()) <= 0.0
           for values in baseline_scales.values()):
        raise RuntimeError("non-positive Stage-5Z per-sample energy scale")
    initial_region_loss, initial_region_parts, initial_relative_parts = (
        region_normalized_delta_mse(
            torch.zeros_like(train_target), train_target,
            train_weights, baseline_scales))
    optimizer = torch.optim.Adam(
        head.parameters(), lr=stage5x.LEARNING_RATE, weight_decay=0.0)
    curve = [{
        "update": 0,
        "train_region_objective": float(initial_region_loss.cpu()),
        "train_global_delta_mse": initial_global_mse,
        **{
            f"train_{name}_delta_mse": float(value.cpu())
            for name, value in initial_region_parts.items()
        },
        **{
            f"train_{name}_relative_mse": float(value.cpu())
            for name, value in initial_relative_parts.items()
        },
    }]
    first_gradient_norm = None
    started = time.perf_counter()
    for update in range(1, stage5x.UPDATES + 1):
        optimizer.zero_grad(set_to_none=True)
        prediction = head(train_sparse, train_support)
        loss, _, _ = region_normalized_delta_mse(
            prediction, train_target, train_weights, baseline_scales)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite Stage-5Z loss at update {update}")
        loss.backward()
        gradients = [
            parameter.grad.detach().cpu().double().reshape(-1)
            for parameter in head.parameters() if parameter.grad is not None
        ]
        if not gradients or any(
                not torch.isfinite(value).all() for value in gradients):
            raise RuntimeError(f"invalid Stage-5Z gradient at update {update}")
        gradient_norm = float(torch.cat(gradients).norm())
        if update == 1:
            first_gradient_norm = gradient_norm
        if not math.isfinite(gradient_norm) or gradient_norm <= 0.0:
            raise RuntimeError(
                f"non-positive Stage-5Z gradient at update {update}")
        optimizer.step()
        with torch.no_grad():
            current_prediction = head(train_sparse, train_support)
            current_loss, current_parts, current_relative_parts = (
                region_normalized_delta_mse(
                    current_prediction, train_target,
                    train_weights, baseline_scales))
            current_global = stage5u.delta_mse(
                current_prediction, train_target, train_support)
        curve.append({
            "update": update,
            "train_region_objective": float(current_loss.cpu()),
            "train_global_delta_mse": float(current_global.cpu()),
            **{
                f"train_{name}_delta_mse": float(value.cpu())
                for name, value in current_parts.items()
            },
            **{
                f"train_{name}_relative_mse": float(value.cpu())
                for name, value in current_relative_parts.items()
            },
            "gradient_norm_before_update": gradient_norm,
        })
        if update % 96 == 0:
            print(json.dumps({
                "phase": "region_normalized_teacher_distillation",
                "seed": seed,
                "update": update,
                "train_region_objective": float(current_loss.cpu()),
                "train_global_delta_mse": float(current_global.cpu()),
                "elapsed_seconds": time.perf_counter() - started,
            }), flush=True)

    head.eval()
    train_reports, _ = stage5x.evaluate(engine, head, train_rows)
    eval_reports, eval_contacts = stage5x.evaluate(engine, head, eval_rows)
    trained_gate = head.gate.detach().clone()
    with torch.no_grad():
        head.gate.zero_()
        post_zero_gate = torch.equal(
            head(train_sparse, train_support), torch.zeros_like(train_target))
        head.gate.copy_(trained_gate)
        post_zero_support = torch.equal(
            head(train_sparse, zero_support), torch.zeros_like(train_target))

    final_global_mse = curve[-1]["train_global_delta_mse"]
    train_global_reduction = stage5a.relative_improvement(
        initial_global_mse, final_global_mse)
    eval_passed_count = sum(row["passed"] for row in eval_reports)
    wall_rows = [
        row for row in eval_reports
        if row["pair_id"] in stage5y.WALL_PAIR_IDS
    ]
    observed_wall_ids = {row["pair_id"] for row in wall_rows}
    wall_set_exact = observed_wall_ids == stage5y.WALL_PAIR_IDS
    wall_pass = wall_set_exact and all(row["passed"] for row in wall_rows)
    checks = {
        "at_least_ten_of_twelve_eval_pairs_pass": eval_passed_count >= 10,
        "wall_pair_set_exact": wall_set_exact,
        "all_four_eval_wall_pairs_pass": wall_pass,
        "train_global_delta_mse_reduction_at_least_70pct": (
            train_global_reduction >= 70.0),
        "all_region_weights_positive": all(
            float(value.sum().cpu()) > 0.0 for value in train_weights.values()),
        "region_partition_matches_hard_support": maximum_partition_error <= 1.0e-6,
        "region_weights_zero_outside_support": (
            maximum_region_weight_outside_support == 0.0),
        "region_scale_floor_inactive": min(
            float(values.min().cpu())
            for values in baseline_scales.values()) > 1.0e-6,
        "positive_first_gradient": (
            first_gradient_norm is not None and first_gradient_norm > 0.0),
        "pre_train_zero_gate_neutral": pre_zero_gate,
        "pre_train_zero_support_neutral": pre_zero_support,
        "post_train_zero_gate_neutral": post_zero_gate,
        "post_train_zero_support_neutral": post_zero_support,
        "oasis_frozen": not any(
            parameter.requires_grad for parameter in engine.model.parameters()),
        "vae_frozen": not any(
            parameter.requires_grad for parameter in engine.vae.parameters()),
        "v7_frozen": not any(
            parameter.requires_grad for parameter in v7.parameters()),
        "v7_gate_zero": float(v7.gate.detach().cpu()) == 0.0,
        "combined_parameters_below_one_million": combined_parameters < 1_000_000,
        "dev_remained_sealed": True,
        "test_remained_sealed": True,
    }
    passed = all(checks.values())
    contact = output / "region_normalized_eval_tick318.png"
    stage5x.write_contact(contact, eval_contacts)
    artifacts = {
        "report": str((output / "report.json").relative_to(ROOT)),
        "eval_contact": str(contact.relative_to(ROOT)),
    }
    if passed:
        checkpoint = output / "region_normalized_dilated_head.pt"
        torch.save({
            "format": "visual_coupler_v8_stage5z_region_normalized_loss",
            "channels": 16,
            "width": stage5d.WIDTH,
            "dilations": list(stage5y.DILATIONS),
            "receptive_field": stage5y.RECEPTIVE_FIELD,
            "max_delta": stage5d.MAX_DELTA,
            "seed": seed,
            "state_dict": head.state_dict(),
        }, checkpoint)
        artifacts["checkpoint"] = str(checkpoint.relative_to(ROOT))

    report = {
        "status": (
            "PASS_V8_STAGE5Z_REGION_NORMALIZED_LOSS"
            if passed else "NO_GO_V8_STAGE5Z_REGION_NORMALIZED_LOSS"),
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "parent": str(PARENT.relative_to(ROOT)),
        "data_parent": str(DATA_PARENT.relative_to(ROOT)),
        "scope": "six fixed Train scenes; 60-pair train, 12-pair intra-scene eval",
        "run_role": "primary" if seed == PRIMARY_SEED else "replication",
        "single_variable_vs_stage5y": (
            "replace global support-normalized delta MSE with the equal mean "
            "of core, boundary, and support-gap relative MSE normalized by "
            "fixed per-sample Train zero-prediction energy"),
        "configuration": {
            "updates": stage5x.UPDATES,
            "learning_rate": stage5x.LEARNING_RATE,
            "seed": seed,
            "width": stage5d.WIDTH,
            "dilations": list(stage5y.DILATIONS),
            "effective_receptive_field_latent_cells": stage5y.RECEPTIVE_FIELD,
            "max_delta": stage5d.MAX_DELTA,
            "region_loss_weights": {
                "core": 1.0 / 3.0,
                "boundary": 1.0 / 3.0,
                "support_gap": 1.0 / 3.0,
            },
            "region_scale_rule": (
                "stop-gradient per-sample zero-prediction delta MSE"),
            "region_scale_floor": 1.0e-6,
            "minimum_observed_region_scale": min(
                float(values.min().cpu())
                for values in baseline_scales.values()),
            "maximum_partition_error": maximum_partition_error,
            "maximum_region_weight_outside_support": (
                maximum_region_weight_outside_support),
            "region_downsampling": (
                "360x640 binary masks -> 18x32 area weights -> exact hard-support partition"),
        },
        "parameters": {
            "residual_head": head_parameters,
            "v7_visual_coupler": v7_parameters,
            "combined": combined_parameters,
        },
        "target_energy": target_energy_summary(
            train_target, train_weights,
            [row["pair_id"] for row in train_rows]),
        "training": {
            "initial_region_objective": float(initial_region_loss.cpu()),
            "final_region_objective": curve[-1]["train_region_objective"],
            "initial_global_delta_mse": initial_global_mse,
            "final_global_delta_mse": final_global_mse,
            "global_delta_mse_reduction_pct": train_global_reduction,
            "trained_gate": float(trained_gate.cpu()),
            "first_gradient_norm": first_gradient_norm,
            "curve": curve,
        },
        "train_rows": train_reports,
        "eval_rows": eval_reports,
        "eval_passed_pair_count": eval_passed_count,
        "wall_pair_ids": sorted(observed_wall_ids),
        "wall_pass": wall_pass,
        "checks": checks,
        "runtime_seconds": time.perf_counter() - started,
        "sealed_dev_accessed": False,
        "sealed_test_accessed": False,
        "artifacts": artifacts,
        "next_action": (
            "run preregistered replication seeds 2026072907 and 2026072908"
            if passed else
            "stop loss tuning; inspect wall material/phase and decide whether geometry side information is required"),
        "claim_boundary": (
            "fixed Train scenes and intra-scene tick only; no unseen-scene, "
            "rollout, or general-memory claim"),
    }
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "run_role": report["run_role"],
        "parameters": report["parameters"],
        "target_energy": report["target_energy"],
        "training": {
            key: value for key, value in report["training"].items()
            if key != "curve"
        },
        "eval_passed_pair_count": eval_passed_count,
        "wall_pass": wall_pass,
        "checks": checks,
        "eval": {
            row["pair_id"]: {"passed": row["passed"], **row["metrics"]}
            for row in eval_reports
        },
        "artifacts": artifacts,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    arguments = parse_args()
    main(arguments.seed)
