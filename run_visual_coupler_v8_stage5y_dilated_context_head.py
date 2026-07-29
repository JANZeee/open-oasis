"""Test a wider latent receptive field with all Stage-5X conditions fixed."""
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


ROOT = Path(__file__).resolve().parent
OUTPUT_STEM = "visual_coupler_v8_stage5y_dilated_context_head"
PROTOCOL = (
    ROOT
    / "research/VISUAL_COUPLER_V8_STAGE5Y_DILATED_CONTEXT_HEAD_2026-07-29.md"
)
PARENT = ROOT / "outputs/visual_coupler_v8_stage5w_expanded_aligned_teachers/report.json"
DATASET = (
    ROOT
    / "outputs/visual_coupler_v8_stage5w_expanded_aligned_teachers/expanded_aligned_teacher_latents.pt"
)
PRIMARY_SEED = 2026072904
REPLICATION_SEEDS = (2026072905, 2026072906)
DILATIONS = (1, 2, 4)
RECEPTIVE_FIELD = 17
WALL_PAIR_IDS = {
    "v7_t02_left_tick318",
    "v7_t02_right_tick318",
    "v7_t03_left_tick318",
    "v7_t03_right_tick318",
}


class DilatedContextResidualHead(nn.Module):
    """Predict a bounded local delta using a 17x17 latent receptive field."""

    def __init__(
            self, channels: int = 16, width: int = stage5d.WIDTH,
            dilations: tuple[int, ...] = DILATIONS):
        super().__init__()
        self.channels = int(channels)
        self.width = int(width)
        self.dilations = tuple(int(value) for value in dilations)
        self.input = nn.Conv2d(self.channels + 1, self.width, 3, padding=1)
        self.context = nn.ModuleList([
            nn.Conv2d(
                self.width, self.width, 3, padding=dilation,
                dilation=dilation, groups=self.width)
            for dilation in self.dilations
        ])
        self.output = nn.Conv2d(self.width, self.channels, 1)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(
            self, latent: torch.Tensor,
            support: torch.Tensor) -> torch.Tensor:
        if latent.ndim != 5:
            raise ValueError("latent must be [B,T,C,H,W]")
        if support.ndim != 4 or support.shape != (
                latent.shape[0], latent.shape[1],
                latent.shape[3], latent.shape[4]):
            raise ValueError("support must be [B,T,H,W]")
        batch, time_steps, channels, height, width = latent.shape
        flat = latent.reshape(
            batch * time_steps, channels, height, width)
        mask = support.reshape(
            batch * time_steps, 1, height, width).to(
                device=latent.device, dtype=latent.dtype)
        hidden = F.silu(self.input(torch.cat([flat, mask], dim=1)))
        for context in self.context:
            hidden = F.silu(hidden + context(hidden))
        raw = self.output(hidden)
        delta = (
            stage5d.MAX_DELTA * torch.tanh(self.gate)
            * torch.tanh(raw) * mask)
        return delta.reshape(
            batch, time_steps, channels, height, width)


def output_for_seed(seed: int) -> Path:
    suffix = "" if seed == PRIMARY_SEED else f"_seed{seed}"
    return ROOT / "outputs" / f"{OUTPUT_STEM}{suffix}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seed", type=int, default=PRIMARY_SEED,
        choices=(PRIMARY_SEED, *REPLICATION_SEEDS))
    return parser.parse_args()


def main(seed: int = PRIMARY_SEED) -> None:
    output = output_for_seed(seed)
    if not PROTOCOL.is_file():
        raise FileNotFoundError(PROTOCOL)
    parent = stage5a.read_json(PARENT)
    if parent.get("status") != "PASS_V8_STAGE5W_EXPANDED_ALIGNED_TEACHERS":
        raise RuntimeError("Stage 5Y requires the accepted Stage-5W cache")
    if seed != PRIMARY_SEED:
        primary_report_path = output_for_seed(PRIMARY_SEED) / "report.json"
        if not primary_report_path.is_file():
            raise RuntimeError("replication requires a completed primary report")
        primary_report = stage5a.read_json(primary_report_path)
        if primary_report.get("status") != "PASS_V8_STAGE5Y_DILATED_CONTEXT_HEAD":
            raise RuntimeError("replication is forbidden after a primary NO_GO")
    if output.exists() and any(output.iterdir()):
        raise RuntimeError("Stage-5Y output must be new or empty")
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
        raise RuntimeError("Stage-5Y split count mismatch")

    train_sparse = stage5x.stack(train_rows, "sparse")
    train_support = stage5x.stack(train_rows, "support")
    train_target = stage5x.stack(train_rows, "target_delta")
    head = DilatedContextResidualHead().to(engine.device).train()
    head_parameters = sum(parameter.numel() for parameter in head.parameters())
    v7_parameters = sum(parameter.numel() for parameter in v7.parameters())
    combined_parameters = head_parameters + v7_parameters
    if head_parameters != 6_417:
        raise RuntimeError(
            f"unexpected Stage-5Y head parameter count: {head_parameters}")

    zero_support = torch.zeros_like(train_support)
    with torch.no_grad():
        pre_zero_gate = torch.equal(
            head(train_sparse, train_support), torch.zeros_like(train_target))
        head.gate.fill_(0.5)
        pre_zero_support = torch.equal(
            head(train_sparse, zero_support), torch.zeros_like(train_target))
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
        prediction = head(train_sparse, train_support)
        loss = stage5u.delta_mse(prediction, train_target, train_support)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite Stage-5Y loss at update {update}")
        loss.backward()
        gradients = [
            parameter.grad.detach().cpu().double().reshape(-1)
            for parameter in head.parameters() if parameter.grad is not None
        ]
        if not gradients or any(
                not torch.isfinite(value).all() for value in gradients):
            raise RuntimeError(f"invalid Stage-5Y gradient at update {update}")
        gradient_norm = float(torch.cat(gradients).norm())
        if update == 1:
            first_gradient_norm = gradient_norm
        if not math.isfinite(gradient_norm) or gradient_norm <= 0.0:
            raise RuntimeError(
                f"non-positive Stage-5Y gradient at update {update}")
        optimizer.step()
        with torch.no_grad():
            current = float(stage5u.delta_mse(
                head(train_sparse, train_support),
                train_target, train_support).cpu())
        curve.append({
            "update": update,
            "train_delta_mse": current,
            "gradient_norm_before_update": gradient_norm,
        })
        if update % 96 == 0:
            print(json.dumps({
                "phase": "dilated_context_teacher_distillation",
                "seed": seed,
                "update": update,
                "train_delta_mse": current,
                "elapsed_seconds": time.perf_counter() - started,
            }), flush=True)

    head.eval()
    train_reports, _ = stage5x.evaluate(engine, head, train_rows)
    eval_reports, eval_contacts = stage5x.evaluate(
        engine, head, eval_rows)
    trained_gate = head.gate.detach().clone()
    with torch.no_grad():
        head.gate.zero_()
        post_zero_gate = torch.equal(
            head(train_sparse, train_support), torch.zeros_like(train_target))
        head.gate.copy_(trained_gate)
        post_zero_support = torch.equal(
            head(train_sparse, zero_support), torch.zeros_like(train_target))

    train_reduction = stage5a.relative_improvement(
        initial_mse, curve[-1]["train_delta_mse"])
    eval_passed_count = sum(row["passed"] for row in eval_reports)
    wall_rows = [
        row for row in eval_reports if row["pair_id"] in WALL_PAIR_IDS
    ]
    observed_wall_ids = {row["pair_id"] for row in wall_rows}
    wall_set_exact = observed_wall_ids == WALL_PAIR_IDS
    wall_pass = wall_set_exact and all(
        row["passed"] for row in wall_rows)
    checks = {
        "at_least_ten_of_twelve_eval_pairs_pass": eval_passed_count >= 10,
        "wall_pair_set_exact": wall_set_exact,
        "all_four_eval_wall_pairs_pass": wall_pass,
        "train_delta_mse_reduction_at_least_70pct": train_reduction >= 70.0,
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
        "test_remained_sealed": True,
    }
    passed = all(checks.values())
    contact = output / "dilated_context_eval_tick318.png"
    stage5x.write_contact(contact, eval_contacts)
    artifacts = {
        "report": str((output / "report.json").relative_to(ROOT)),
        "eval_contact": str(contact.relative_to(ROOT)),
    }
    if passed:
        checkpoint = output / "dilated_context_head.pt"
        torch.save({
            "format": "visual_coupler_v8_stage5y_dilated_context_head",
            "channels": 16,
            "width": stage5d.WIDTH,
            "dilations": list(DILATIONS),
            "receptive_field": RECEPTIVE_FIELD,
            "max_delta": stage5d.MAX_DELTA,
            "seed": seed,
            "state_dict": head.state_dict(),
        }, checkpoint)
        artifacts["checkpoint"] = str(checkpoint.relative_to(ROOT))

    report = {
        "status": (
            "PASS_V8_STAGE5Y_DILATED_CONTEXT_HEAD"
            if passed else "NO_GO_V8_STAGE5Y_DILATED_CONTEXT_HEAD"),
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "parent": str(PARENT.relative_to(ROOT)),
        "scope": "six fixed Train scenes; 60-pair train, 12-pair intra-scene eval",
        "run_role": "primary" if seed == PRIMARY_SEED else "replication",
        "single_variable_vs_stage5x": (
            "replace one depthwise context convolution with three sequential "
            "depthwise residual convolutions at dilations 1, 2, and 4; all "
            "data, targets, loss, width, optimizer, budget, and gates fixed"),
        "configuration": {
            "updates": stage5x.UPDATES,
            "learning_rate": stage5x.LEARNING_RATE,
            "seed": seed,
            "width": stage5d.WIDTH,
            "dilations": list(DILATIONS),
            "effective_receptive_field_latent_cells": RECEPTIVE_FIELD,
            "max_delta": stage5d.MAX_DELTA,
        },
        "parameters": {
            "residual_head": head_parameters,
            "stage5x_residual_head": 5_777,
            "increase_vs_stage5x": head_parameters - 5_777,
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
            "run preregistered replication seeds 2026072905 and 2026072906"
            if passed else
            "diagnose wall phase versus low-energy boundary, then choose exactly one Stage-5Y-B branch"),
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
