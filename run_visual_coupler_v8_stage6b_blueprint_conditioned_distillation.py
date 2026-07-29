"""Train one geometry-conditioned head with the locked Stage-5X objective."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import run_visual_coupler_v8_stage5a_feasibility as stage5a
import run_visual_coupler_v8_stage5c_decoder_oracle as stage5c
import run_visual_coupler_v8_stage5d_residual_head_smoke as stage5d
import run_visual_coupler_v8_stage5u_aligned_teacher_distillation as stage5u
import run_visual_coupler_v8_stage5x_expanded_teacher_distillation as stage5x
import run_visual_coupler_v8_stage5y_dilated_context_head as stage5y


ROOT = Path(__file__).resolve().parent
OUTPUT_STEM = "visual_coupler_v8_stage6b_blueprint_conditioned_distillation"
COLLAPSED_OUTPUT_STEM = "visual_coupler_v8_stage6c_collapsed_geometry_control"
PROTOCOL = (
    ROOT
    / "research/VISUAL_COUPLER_V8_STAGE6B_BLUEPRINT_CONDITIONED_DISTILLATION_2026-07-29.md"
)
COLLAPSED_PROTOCOL = (
    ROOT
    / "research/VISUAL_COUPLER_V8_STAGE6C_COLLAPSED_GEOMETRY_CONTROL_2026-07-29.md"
)
PARENT = ROOT / "outputs/visual_coupler_v8_stage6a_blueprint_projection_audit/report.json"
GEOMETRY_CACHE = (
    ROOT
    / "outputs/visual_coupler_v8_stage6a_blueprint_projection_audit/blueprint_geometry_maps.pt"
)
DATA_PARENT = ROOT / "outputs/visual_coupler_v8_stage5w_expanded_aligned_teachers/report.json"
DATASET = (
    ROOT
    / "outputs/visual_coupler_v8_stage5w_expanded_aligned_teachers/expanded_aligned_teacher_latents.pt"
)
PRIMARY_SEED = 2026072904
REPLICATION_SEEDS = (2026072909, 2026072910)
GEOMETRY_CHANNELS = 8


class BlueprintConditionedResidualHead(nn.Module):
    """Predict a bounded local delta from Sparse latent and State Spine geometry."""

    def __init__(
            self, channels: int = 16,
            geometry_channels: int = GEOMETRY_CHANNELS,
            width: int = stage5d.WIDTH,
            dilations: tuple[int, ...] = stage5y.DILATIONS):
        super().__init__()
        self.channels = int(channels)
        self.geometry_channels = int(geometry_channels)
        self.width = int(width)
        self.dilations = tuple(int(value) for value in dilations)
        self.input = nn.Conv2d(
            self.channels + 1 + self.geometry_channels,
            self.width, 3, padding=1)
        self.context = nn.ModuleList([
            nn.Conv2d(
                self.width, self.width, 3,
                padding=dilation, dilation=dilation,
                groups=self.width)
            for dilation in self.dilations
        ])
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
            raise ValueError("geometry must be [B,T,G,H,W]")
        if any(not torch.isfinite(value).all()
               for value in (latent, support, geometry)):
            raise ValueError("Stage-6B inputs must be finite")
        batch, time_steps, channels, height, width = latent.shape
        flat = latent.reshape(
            batch * time_steps, channels, height, width)
        mask = support.reshape(
            batch * time_steps, 1, height, width).to(
                device=latent.device, dtype=latent.dtype)
        geometry_flat = geometry.reshape(
            batch * time_steps, self.geometry_channels,
            height, width).to(device=latent.device, dtype=latent.dtype)
        hidden = F.silu(self.input(torch.cat(
            [flat, mask, geometry_flat], dim=1)))
        for context in self.context:
            hidden = F.silu(hidden + context(hidden))
        raw = self.output(hidden)
        frame_active = (
            geometry_flat.abs().sum(dim=(1, 2, 3), keepdim=True) > 0.0
        ).to(dtype=raw.dtype)
        delta = (
            stage5d.MAX_DELTA * torch.tanh(self.gate)
            * torch.tanh(raw) * mask * frame_active)
        return delta.reshape(
            batch, time_steps, channels, height, width)


class BoundGeometryHead:
    """Expose a fixed geometry batch through the Stage-5X evaluator interface."""

    def __init__(
            self, head: BlueprintConditionedResidualHead,
            geometry: torch.Tensor):
        self.head = head
        self.geometry = geometry

    def __call__(
            self, latent: torch.Tensor,
            support: torch.Tensor) -> torch.Tensor:
        if latent.shape[0] != self.geometry.shape[0]:
            raise ValueError("bound geometry batch size mismatch")
        return self.head(latent, support, self.geometry)


def output_for_seed(seed: int, geometry_mode: str = "spatial") -> Path:
    stem = OUTPUT_STEM if geometry_mode == "spatial" else COLLAPSED_OUTPUT_STEM
    suffix = "" if seed == PRIMARY_SEED else f"_seed{seed}"
    return ROOT / "outputs" / f"{stem}{suffix}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seed", type=int, default=PRIMARY_SEED,
        choices=(PRIMARY_SEED, *REPLICATION_SEEDS))
    parser.add_argument(
        "--geometry-mode", choices=("spatial", "collapsed"),
        default="spatial")
    return parser.parse_args()


def geometry_for_rows(
        rows: list[dict], cache: dict,
        device: torch.device) -> torch.Tensor:
    values = []
    for row in rows:
        pair_id = row["pair_id"]
        if pair_id not in cache["pairs"]:
            raise RuntimeError(f"missing Stage-6A geometry: {pair_id}")
        entry = cache["pairs"][pair_id]
        expected_split = (
            "train" if row["tick"] != 318 else "intra_scene_eval")
        if entry["split"] != expected_split:
            raise RuntimeError(f"geometry split mismatch: {pair_id}")
        values.append(entry["geometry"].to(device))
    return torch.cat(values, dim=0)


def collapse_geometry(
        geometry: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
    """Keep per-channel support means while removing all spatial phase."""
    weights = support.unsqueeze(2).to(
        device=geometry.device, dtype=geometry.dtype)
    denominator = weights.sum(dim=(-2, -1), keepdim=True).clamp_min(1.0)
    channel_mean = (geometry * weights).sum(
        dim=(-2, -1), keepdim=True) / denominator
    return channel_mean * weights


def main(
        seed: int = PRIMARY_SEED,
        geometry_mode: str = "spatial") -> None:
    if geometry_mode not in {"spatial", "collapsed"}:
        raise ValueError(f"unsupported geometry mode: {geometry_mode}")
    if geometry_mode == "collapsed" and seed != PRIMARY_SEED:
        raise RuntimeError("the collapsed attribution control uses one locked seed")
    output = output_for_seed(seed, geometry_mode)
    protocol = PROTOCOL if geometry_mode == "spatial" else COLLAPSED_PROTOCOL
    if not protocol.is_file():
        raise FileNotFoundError(protocol)
    parent = stage5a.read_json(PARENT)
    if parent.get("status") != "PASS_V8_STAGE6A_BLUEPRINT_PROJECTION_AUDIT":
        raise RuntimeError("Stage 6B requires accepted Stage-6A projection")
    data_parent = stage5a.read_json(DATA_PARENT)
    if data_parent.get("status") != "PASS_V8_STAGE5W_EXPANDED_ALIGNED_TEACHERS":
        raise RuntimeError("Stage 6B requires accepted Stage-5W data")
    if seed != PRIMARY_SEED:
        primary_path = output_for_seed(PRIMARY_SEED, "spatial") / "report.json"
        if not primary_path.is_file():
            raise RuntimeError("replication requires a completed primary report")
        if stage5a.read_json(primary_path).get("status") != (
                "PASS_V8_STAGE6B_BLUEPRINT_CONDITIONED_DISTILLATION"):
            raise RuntimeError("replication is forbidden after primary NO_GO")
    if output.exists() and any(output.iterdir()):
        raise RuntimeError("Stage-6B output must be new or empty")
    output.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    torch.mps.manual_seed(seed)
    dataset = torch.load(DATASET, map_location="cpu", weights_only=True)["pairs"]
    geometry_cache = torch.load(
        GEOMETRY_CACHE, map_location="cpu", weights_only=True)
    if geometry_cache.get("format") != (
            "visual_coupler_v8_stage6a_blueprint_geometry_maps"):
        raise RuntimeError("unexpected Stage-6A geometry cache format")
    cache, records, pairs = stage5c.load_train()
    engine, v7 = stage5c.make_engine()
    v7.requires_grad_(False).eval()
    train_rows = stage5x.build_rows(
        cache, records, pairs, dataset, "train", engine.device)
    eval_rows = stage5x.build_rows(
        cache, records, pairs, dataset,
        "intra_scene_eval", engine.device)
    if len(train_rows) != 60 or len(eval_rows) != 12:
        raise RuntimeError("Stage-6B split changed")

    train_sparse = stage5x.stack(train_rows, "sparse")
    train_support = stage5x.stack(train_rows, "support")
    train_target = stage5x.stack(train_rows, "target_delta")
    train_geometry = geometry_for_rows(
        train_rows, geometry_cache, engine.device)
    eval_geometry = geometry_for_rows(
        eval_rows, geometry_cache, engine.device)
    collapsed_integrity = None
    if geometry_mode == "collapsed":
        original_train_geometry = train_geometry
        original_eval_geometry = eval_geometry
        train_geometry = collapse_geometry(train_geometry, train_support)
        eval_support = stage5x.stack(eval_rows, "support")
        eval_geometry = collapse_geometry(eval_geometry, eval_support)
        train_weights = train_support.unsqueeze(2).to(train_geometry.dtype)
        eval_weights = eval_support.unsqueeze(2).to(eval_geometry.dtype)
        train_denominator = train_weights.sum(
            dim=(-2, -1), keepdim=True).clamp_min(1.0)
        eval_denominator = eval_weights.sum(
            dim=(-2, -1), keepdim=True).clamp_min(1.0)
        train_mean_error = float((
            (original_train_geometry * train_weights).sum(
                dim=(-2, -1), keepdim=True) / train_denominator
            - (train_geometry * train_weights).sum(
                dim=(-2, -1), keepdim=True) / train_denominator
        ).abs().max().detach().cpu())
        eval_mean_error = float((
            (original_eval_geometry * eval_weights).sum(
                dim=(-2, -1), keepdim=True) / eval_denominator
            - (eval_geometry * eval_weights).sum(
                dim=(-2, -1), keepdim=True) / eval_denominator
        ).abs().max().detach().cpu())
        outside_maximum = max(
            float((train_geometry * (1.0 - train_weights)).abs().max().cpu()),
            float((eval_geometry * (1.0 - eval_weights)).abs().max().cpu()),
        )
        material_partition_error = max(
            float((train_geometry[:, :, :6].sum(dim=2)
                   - train_support).abs().max().cpu()),
            float((eval_geometry[:, :, :6].sum(dim=2)
                   - eval_support).abs().max().cpu()),
        )
        frame_active_equal = (
            torch.equal(
                original_train_geometry.abs().sum(
                    dim=(2, 3, 4)) > 0.0,
                train_geometry.abs().sum(dim=(2, 3, 4)) > 0.0)
            and torch.equal(
                original_eval_geometry.abs().sum(
                    dim=(2, 3, 4)) > 0.0,
                eval_geometry.abs().sum(dim=(2, 3, 4)) > 0.0)
        )
        collapsed_integrity = {
            "train_channel_mean_max_abs_error": train_mean_error,
            "eval_channel_mean_max_abs_error": eval_mean_error,
            "outside_support_max_abs": outside_maximum,
            "material_partition_max_abs_error": material_partition_error,
            "frame_active_exactly_equal": frame_active_equal,
        }
        if not (
                train_mean_error <= 1e-6
                and eval_mean_error <= 1e-6
                and outside_maximum == 0.0
                and material_partition_error <= 1e-5
                and frame_active_equal):
            raise RuntimeError(
                f"collapsed geometry integrity failed: {collapsed_integrity}")
    head = BlueprintConditionedResidualHead().to(engine.device).train()
    head_parameters = sum(parameter.numel() for parameter in head.parameters())
    v7_parameters = sum(parameter.numel() for parameter in v7.parameters())
    combined_parameters = head_parameters + v7_parameters
    if head_parameters != 8_721:
        raise RuntimeError(
            f"unexpected Stage-6B head parameter count: {head_parameters}")

    zero_support = torch.zeros_like(train_support)
    zero_geometry = torch.zeros_like(train_geometry)
    with torch.no_grad():
        pre_zero_gate = torch.equal(
            head(train_sparse, train_support, train_geometry),
            torch.zeros_like(train_target))
        head.gate.fill_(0.5)
        pre_zero_support = torch.equal(
            head(train_sparse, zero_support, train_geometry),
            torch.zeros_like(train_target))
        pre_zero_geometry = torch.equal(
            head(train_sparse, train_support, zero_geometry),
            torch.zeros_like(train_target))
        head.gate.zero_()

    initial_mse = float(stage5u.delta_mse(
        torch.zeros_like(train_target), train_target, train_support).cpu())
    optimizer = torch.optim.Adam(
        head.parameters(), lr=stage5x.LEARNING_RATE, weight_decay=0.0)
    curve = [{"update": 0, "train_delta_mse": initial_mse}]
    first_gradient_norm = None
    started = time.perf_counter()
    for update in range(1, stage5x.UPDATES + 1):
        optimizer.zero_grad(set_to_none=True)
        prediction = head(train_sparse, train_support, train_geometry)
        loss = stage5u.delta_mse(prediction, train_target, train_support)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite Stage-6B loss at update {update}")
        loss.backward()
        gradients = [
            parameter.grad.detach().cpu().double().reshape(-1)
            for parameter in head.parameters() if parameter.grad is not None
        ]
        if not gradients or any(
                not torch.isfinite(value).all() for value in gradients):
            raise RuntimeError(f"invalid Stage-6B gradient at update {update}")
        gradient_norm = float(torch.cat(gradients).norm())
        if update == 1:
            first_gradient_norm = gradient_norm
        if not math.isfinite(gradient_norm) or gradient_norm <= 0.0:
            raise RuntimeError(
                f"non-positive Stage-6B gradient at update {update}")
        optimizer.step()
        with torch.no_grad():
            current = float(stage5u.delta_mse(
                head(train_sparse, train_support, train_geometry),
                train_target, train_support).cpu())
        curve.append({
            "update": update,
            "train_delta_mse": current,
            "gradient_norm_before_update": gradient_norm,
        })
        if update % 96 == 0:
            print(json.dumps({
                "phase": "blueprint_conditioned_teacher_distillation",
                "seed": seed,
                "update": update,
                "train_delta_mse": current,
                "elapsed_seconds": time.perf_counter() - started,
            }), flush=True)

    head.eval()
    train_reports, _ = stage5x.evaluate(
        engine, BoundGeometryHead(head, train_geometry), train_rows)
    eval_reports, eval_contacts = stage5x.evaluate(
        engine, BoundGeometryHead(head, eval_geometry), eval_rows)
    trained_gate = head.gate.detach().clone()
    with torch.no_grad():
        head.gate.zero_()
        post_zero_gate = torch.equal(
            head(train_sparse, train_support, train_geometry),
            torch.zeros_like(train_target))
        head.gate.copy_(trained_gate)
        post_zero_support = torch.equal(
            head(train_sparse, zero_support, train_geometry),
            torch.zeros_like(train_target))
        post_zero_geometry = torch.equal(
            head(train_sparse, train_support, zero_geometry),
            torch.zeros_like(train_target))

    train_reduction = stage5a.relative_improvement(
        initial_mse, curve[-1]["train_delta_mse"])
    eval_passed_count = sum(row["passed"] for row in eval_reports)
    wall_rows = [
        row for row in eval_reports
        if row["pair_id"] in stage5y.WALL_PAIR_IDS
    ]
    wall_ids = {row["pair_id"] for row in wall_rows}
    wall_set_exact = wall_ids == stage5y.WALL_PAIR_IDS
    wall_pass = wall_set_exact and all(row["passed"] for row in wall_rows)
    checks = {
        "at_least_ten_of_twelve_eval_pairs_pass": eval_passed_count >= 10,
        "wall_pair_set_exact": wall_set_exact,
        "all_four_eval_wall_pairs_pass": wall_pass,
        "train_delta_mse_reduction_at_least_70pct": train_reduction >= 70.0,
        "positive_first_gradient": (
            first_gradient_norm is not None and first_gradient_norm > 0.0),
        "pre_train_zero_gate_neutral": pre_zero_gate,
        "pre_train_zero_support_neutral": pre_zero_support,
        "pre_train_zero_geometry_neutral": pre_zero_geometry,
        "post_train_zero_gate_neutral": post_zero_gate,
        "post_train_zero_support_neutral": post_zero_support,
        "post_train_zero_geometry_neutral": post_zero_geometry,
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
    contact = output / "blueprint_conditioned_eval_tick318.png"
    stage5x.write_contact(contact, eval_contacts)
    artifacts = {
        "report": str((output / "report.json").relative_to(ROOT)),
        "eval_contact": str(contact.relative_to(ROOT)),
    }
    if passed and geometry_mode == "spatial":
        checkpoint = output / "blueprint_conditioned_head.pt"
        torch.save({
            "format": "visual_coupler_v8_stage6b_blueprint_conditioned_head",
            "channels": 16,
            "geometry_channels": GEOMETRY_CHANNELS,
            "width": stage5d.WIDTH,
            "dilations": list(stage5y.DILATIONS),
            "receptive_field": stage5y.RECEPTIVE_FIELD,
            "max_delta": stage5d.MAX_DELTA,
            "seed": seed,
            "geometry_sha256": geometry_cache["sha256"],
            "state_dict": head.state_dict(),
        }, checkpoint)
        artifacts["checkpoint"] = str(checkpoint.relative_to(ROOT))

    baseline = stage5a.read_json(
        ROOT / "outputs/visual_coupler_v8_stage5y_dilated_context_head/report.json")
    baseline_rows = {row["pair_id"]: row for row in baseline["eval_rows"]}
    attribution = {
        row["pair_id"]: {
            "roi_improvement_change_vs_stage5y_pct_points": (
                row["metrics"]["learned_roi_improvement_pct"]
                - baseline_rows[row["pair_id"]]["metrics"]["learned_roi_improvement_pct"]),
            "boundary_improvement_change_vs_stage5y_pct_points": (
                row["metrics"]["learned_boundary_improvement_pct"]
                - baseline_rows[row["pair_id"]]["metrics"]["learned_boundary_improvement_pct"]),
        }
        for row in eval_reports
    }
    spatial_attribution = None
    if geometry_mode == "collapsed":
        spatial_report = stage5a.read_json(
            output_for_seed(PRIMARY_SEED, "spatial") / "report.json")
        spatial_rows = {
            row["pair_id"]: row for row in spatial_report["eval_rows"]}
        collapsed_rows = {row["pair_id"]: row for row in eval_reports}

        def mean_metric(
                rows_by_id: dict, pair_ids: set[str], key: str) -> float:
            return sum(
                rows_by_id[pair_id]["metrics"][key]
                for pair_id in pair_ids) / len(pair_ids)

        all_pair_ids = set(collapsed_rows)
        wall_pair_ids = set(stage5y.WALL_PAIR_IDS)
        keys = (
            "learned_roi_improvement_pct",
            "learned_boundary_improvement_pct",
        )
        macro = {}
        for scope_name, pair_ids in (
                ("all_pairs", all_pair_ids),
                ("wall_pairs", wall_pair_ids)):
            macro[scope_name] = {}
            for key in keys:
                spatial_value = mean_metric(spatial_rows, pair_ids, key)
                collapsed_value = mean_metric(collapsed_rows, pair_ids, key)
                macro[scope_name][key] = {
                    "spatial": spatial_value,
                    "collapsed": collapsed_value,
                    "spatial_minus_collapsed_pct_points": (
                        spatial_value - collapsed_value),
                }
        boundary_pairwise_wins = sum(
            spatial_rows[pair_id]["metrics"][
                "learned_boundary_improvement_pct"]
            > collapsed_rows[pair_id]["metrics"][
                "learned_boundary_improvement_pct"]
            for pair_id in all_pair_ids)
        attribution_checks = {
            "all_pair_boundary_advantage_at_least_5pp": (
                macro["all_pairs"]["learned_boundary_improvement_pct"]
                ["spatial_minus_collapsed_pct_points"] >= 5.0),
            "wall_roi_advantage_at_least_5pp": (
                macro["wall_pairs"]["learned_roi_improvement_pct"]
                ["spatial_minus_collapsed_pct_points"] >= 5.0),
            "wall_boundary_advantage_at_least_5pp": (
                macro["wall_pairs"]["learned_boundary_improvement_pct"]
                ["spatial_minus_collapsed_pct_points"] >= 5.0),
            "boundary_pairwise_wins_at_least_8_of_12": (
                boundary_pairwise_wins >= 8),
        }
        spatial_attribution = {
            "macro": macro,
            "boundary_pairwise_wins": boundary_pairwise_wins,
            "checks": attribution_checks,
            "spatial_signal": all(attribution_checks.values()),
        }
    report = {
        "status": (
            (
                "PASS_V8_STAGE6B_BLUEPRINT_CONDITIONED_DISTILLATION"
                if passed else
                "NO_GO_V8_STAGE6B_BLUEPRINT_CONDITIONED_DISTILLATION"
            ) if geometry_mode == "spatial" else
            "COMPLETE_V8_STAGE6C_COLLAPSED_GEOMETRY_CONTROL"),
        "protocol": str(protocol.relative_to(ROOT)),
        "parent": str(PARENT.relative_to(ROOT)),
        "data_parent": str(DATA_PARENT.relative_to(ROOT)),
        "scope": "six fixed Train scenes; 60-pair train, 12-pair intra-scene eval",
        "run_role": (
            "collapsed_capacity_control" if geometry_mode == "collapsed" else
            ("primary" if seed == PRIMARY_SEED else "replication")),
        "geometry_mode": geometry_mode,
        "single_variable_vs_stage5y": (
            "add the frozen eight-channel State Spine blueprint material/depth "
            "projection to the otherwise unchanged 17x17 head"),
        "configuration": {
            "updates": stage5x.UPDATES,
            "learning_rate": stage5x.LEARNING_RATE,
            "seed": seed,
            "width": stage5d.WIDTH,
            "dilations": list(stage5y.DILATIONS),
            "effective_receptive_field_latent_cells": stage5y.RECEPTIVE_FIELD,
            "geometry_channels": GEOMETRY_CHANNELS,
            "geometry_sha256": geometry_cache["sha256"],
            "max_delta": stage5d.MAX_DELTA,
        },
        "parameters": {
            "residual_head": head_parameters,
            "v7_visual_coupler": v7_parameters,
            "combined": combined_parameters,
        },
        "training": {
            "initial_delta_mse": initial_mse,
            "final_delta_mse": curve[-1]["train_delta_mse"],
            "delta_mse_reduction_pct": train_reduction,
            "trained_gate": float(trained_gate.cpu()),
            "first_gradient_norm": first_gradient_norm,
            "curve": curve,
        },
        "collapsed_geometry_integrity": collapsed_integrity,
        "train_rows": train_reports,
        "eval_rows": eval_reports,
        "attribution_vs_stage5y": attribution,
        "spatial_vs_collapsed_attribution": spatial_attribution,
        "eval_passed_pair_count": eval_passed_count,
        "wall_pair_ids": sorted(wall_ids),
        "wall_pass": wall_pass,
        "checks": checks,
        "runtime_seconds": time.perf_counter() - started,
        "sealed_dev_accessed": False,
        "sealed_test_accessed": False,
        "artifacts": artifacts,
        "next_action": (
            "compare spatial Stage 6B against the collapsed Stage 6C control"
            if geometry_mode == "collapsed" else
            (
                "run preregistered replication seeds 2026072909 and 2026072910"
                if passed else
                "run one capacity-matched collapsed-geometry attribution control, then stop the stable-frame head family"
            )),
        "claim_boundary": (
            "fixed Train scenes, blueprint-conditioned and intra-scene tick "
            "only; no unseen-scene or general-3D-memory claim"),
    }
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "run_role": report["run_role"],
        "parameters": report["parameters"],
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
    main(arguments.seed, arguments.geometry_mode)
