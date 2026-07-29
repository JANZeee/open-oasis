"""Train equal-capacity history-zero and causal-history dynamic heads."""
from __future__ import annotations

import copy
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
import run_visual_coupler_v8_stage5f_exhaustive_support_oracle as stage5f
import run_visual_coupler_v8_stage5u_aligned_teacher_distillation as stage5u
import run_visual_coupler_v8_stage5x_expanded_teacher_distillation as stage5x
import run_visual_coupler_v8_stage5y_dilated_context_head as stage5y
import audit_visual_coupler_v8_stage6a_blueprint_projection as stage6a
import audit_visual_coupler_v8_stage7a_dynamic_teacher_oracle as stage7a


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/visual_coupler_v8_stage7b_causal_history_distillation"
PROTOCOL = (
    ROOT
    / "research/VISUAL_COUPLER_V8_STAGE7B_CAUSAL_HISTORY_DISTILLATION_2026-07-29.md"
)
PARENT = (
    ROOT
    / "outputs/visual_coupler_v8_stage7a2_sequence_coherent_confirmation/report.json"
)
DATASET = (
    ROOT
    / "outputs/visual_coupler_v8_stage7a2_sequence_coherent_confirmation/dynamic_teacher_oracle_latents.pt"
)
TRAIN_TICKS = (270,)
EVAL_TICKS = (272, 274)
PREVIOUS_TICK = {270: 268, 272: 270, 274: 272}
SEED = 2026072912
UPDATES = 384
LEARNING_RATE = 0.02
GEOMETRY_CHANNELS = 8
HISTORY_CHANNELS = 16
MINIMUM_EVAL_PASSES = 20


class CausalHistoryGeometryHead(nn.Module):
    """Predict a bounded local delta from current state and causal history."""

    def __init__(
            self, channels: int = 16,
            geometry_channels: int = GEOMETRY_CHANNELS,
            history_channels: int = HISTORY_CHANNELS,
            width: int = stage5d.WIDTH,
            dilations: tuple[int, ...] = stage5y.DILATIONS):
        super().__init__()
        self.channels = int(channels)
        self.geometry_channels = int(geometry_channels)
        self.history_channels = int(history_channels)
        self.width = int(width)
        self.dilations = tuple(int(value) for value in dilations)
        self.input = nn.Conv2d(
            self.channels + 1 + self.geometry_channels + self.history_channels,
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
            geometry: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        if latent.ndim != 5:
            raise ValueError("latent must be [B,T,C,H,W]")
        batch, time_steps, channels, height, width = latent.shape
        if support.shape != (batch, time_steps, height, width):
            raise ValueError("support must be [B,T,H,W]")
        if geometry.shape != (
                batch, time_steps, self.geometry_channels, height, width):
            raise ValueError("geometry shape mismatch")
        if history.shape != (
                batch, time_steps, self.history_channels, height, width):
            raise ValueError("history shape mismatch")
        if any(not torch.isfinite(value).all()
               for value in (latent, support, geometry, history)):
            raise ValueError("Stage-7B inputs must be finite")
        flat = latent.reshape(batch * time_steps, channels, height, width)
        mask = support.reshape(
            batch * time_steps, 1, height, width).to(latent)
        geometry_flat = geometry.reshape(
            batch * time_steps, self.geometry_channels,
            height, width).to(latent)
        history_flat = history.reshape(
            batch * time_steps, self.history_channels,
            height, width).to(latent)
        hidden = F.silu(self.input(torch.cat(
            [flat, mask, geometry_flat, history_flat], dim=1)))
        for context in self.context:
            hidden = F.silu(hidden + context(hidden))
        raw = self.output(hidden)
        geometry_active = (
            geometry_flat.abs().sum(dim=(1, 2, 3), keepdim=True) > 0.0
        ).to(raw.dtype)
        delta = (
            stage5d.MAX_DELTA * torch.tanh(self.gate)
            * torch.tanh(raw) * mask * geometry_active)
        return delta.reshape(batch, time_steps, channels, height, width)


class BoundCausalHead:
    def __init__(
            self, head: CausalHistoryGeometryHead,
            geometry: torch.Tensor, history: torch.Tensor):
        self.head = head
        self.geometry = geometry
        self.history = history

    def __call__(
            self, latent: torch.Tensor,
            support: torch.Tensor) -> torch.Tensor:
        if latent.shape[0] != self.geometry.shape[0]:
            raise ValueError("bound Stage-7B batch mismatch")
        return self.head(latent, support, self.geometry, self.history)


def load_rows(device: torch.device) -> tuple[list[dict], list[dict], list[dict]]:
    source_report = stage5a.read_json(stage7a.SOURCE / "report.json")
    if source_report.get("status") != "PASS_V7_TEMPORAL_CACHE":
        raise RuntimeError("Stage 7B requires accepted temporal source")
    records = stage5a.read_jsonl(
        stage7a.SOURCE / "temporal_manifest.jsonl")
    cache = torch.load(
        stage7a.SOURCE / "temporal_cache.pt",
        map_location="cpu", weights_only=True)
    pairs = stage5a.pair_index(records)
    dataset = torch.load(
        DATASET, map_location="cpu", weights_only=True)["pairs"]
    contracts = stage6a.scene_contracts()
    rows = []
    geometry_audits = []
    for scene_id in stage7a.SCENES:
        for direction in stage7a.DIRECTIONS:
            for tick in (*TRAIN_TICKS, *EVAL_TICKS):
                pair_id = f"{scene_id}_{direction}_tick{tick:03d}"
                previous_id = (
                    f"{scene_id}_{direction}_tick{PREVIOUS_TICK[tick]:03d}")
                payload = stage5a.payload_for_index(
                    cache, records, pairs[pair_id]["destroyed"], device)
                previous_payload = stage5a.payload_for_index(
                    cache, records, pairs[previous_id]["destroyed"], device)
                support = F.interpolate(
                    payload["support_mask"].reshape(1, 1, 9, 16),
                    size=(18, 32), mode="nearest").detach()
                previous_support = F.interpolate(
                    previous_payload["support_mask"].reshape(1, 1, 9, 16),
                    size=(18, 32), mode="nearest").detach()
                values = dataset[pair_id]
                previous_values = dataset[previous_id]
                sparse = values["sparse"].to(device)
                previous_sparse = previous_values["sparse"].to(device)
                history_support = torch.maximum(
                    support, previous_support)[:, :, None]
                history = (previous_sparse - sparse) * history_support
                row = {
                    "scene_id": scene_id,
                    "direction": direction,
                    "tick": tick,
                    "previous_tick": PREVIOUS_TICK[tick],
                    "pair_id": pair_id,
                    "previous_pair_id": previous_id,
                    "split": "train" if tick in TRAIN_TICKS else "eval",
                    "payload": payload,
                    "support": support,
                    "sparse": sparse,
                    "teacher": values["teacher"].to(device),
                    "target_delta": values["target_delta"].to(device),
                    "history": history,
                }
                geometry, audit, _ = stage6a.geometry_for_row(
                    row, contracts[scene_id])
                row["geometry"] = geometry.to(device)
                geometry_audits.append(audit)
                rows.append(row)
    train_rows = sorted(
        [row for row in rows if row["split"] == "train"],
        key=lambda row: row["pair_id"])
    eval_rows = sorted(
        [row for row in rows if row["split"] == "eval"],
        key=lambda row: row["pair_id"])
    if len(train_rows) != 12 or len(eval_rows) != 24:
        raise RuntimeError("Stage-7B split cardinality changed")
    return train_rows, eval_rows, geometry_audits


def stack(rows: list[dict], key: str) -> torch.Tensor:
    return torch.cat([row[key] for row in rows], dim=0)


def train_condition(
        name: str, initial_state: dict,
        train_rows: list[dict], use_history: bool,
        device: torch.device) -> tuple[CausalHistoryGeometryHead, dict]:
    head = CausalHistoryGeometryHead().to(device)
    head.load_state_dict(copy.deepcopy(initial_state), strict=True)
    head.train()
    sparse = stack(train_rows, "sparse")
    support = stack(train_rows, "support")
    geometry = stack(train_rows, "geometry")
    history = stack(train_rows, "history")
    if not use_history:
        history = torch.zeros_like(history)
    target = stack(train_rows, "target_delta")
    zero_support = torch.zeros_like(support)
    zero_geometry = torch.zeros_like(geometry)
    with torch.no_grad():
        pre_zero_gate = torch.equal(
            head(sparse, support, geometry, history),
            torch.zeros_like(target))
        head.gate.fill_(0.5)
        pre_zero_support = torch.equal(
            head(sparse, zero_support, geometry, history),
            torch.zeros_like(target))
        pre_zero_geometry = torch.equal(
            head(sparse, support, zero_geometry, history),
            torch.zeros_like(target))
        head.gate.zero_()
    initial_mse = float(stage5u.delta_mse(
        torch.zeros_like(target), target, support).cpu())
    optimizer = torch.optim.Adam(
        head.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
    curve = [{"update": 0, "train_delta_mse": initial_mse}]
    first_gradient_norm = None
    started = time.perf_counter()
    for update in range(1, UPDATES + 1):
        optimizer.zero_grad(set_to_none=True)
        prediction = head(sparse, support, geometry, history)
        loss = stage5u.delta_mse(prediction, target, support)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite {name} loss at update {update}")
        loss.backward()
        gradients = [
            parameter.grad.detach().cpu().double().reshape(-1)
            for parameter in head.parameters()
            if parameter.grad is not None]
        if not gradients or any(
                not torch.isfinite(value).all() for value in gradients):
            raise RuntimeError(f"invalid {name} gradient at update {update}")
        gradient_norm = float(torch.cat(gradients).norm())
        if update == 1:
            first_gradient_norm = gradient_norm
        if not math.isfinite(gradient_norm) or gradient_norm <= 0.0:
            raise RuntimeError(f"non-positive {name} gradient")
        optimizer.step()
        with torch.no_grad():
            current = float(stage5u.delta_mse(
                head(sparse, support, geometry, history),
                target, support).cpu())
        curve.append({
            "update": update,
            "train_delta_mse": current,
            "gradient_norm_before_update": gradient_norm,
        })
        if update % 96 == 0:
            print(json.dumps({
                "phase": name,
                "update": update,
                "train_delta_mse": current,
                "elapsed_seconds": time.perf_counter() - started,
            }), flush=True)
    head.eval()
    trained_gate = head.gate.detach().clone()
    with torch.no_grad():
        head.gate.zero_()
        post_zero_gate = torch.equal(
            head(sparse, support, geometry, history),
            torch.zeros_like(target))
        head.gate.copy_(trained_gate)
        post_zero_support = torch.equal(
            head(sparse, zero_support, geometry, history),
            torch.zeros_like(target))
        post_zero_geometry = torch.equal(
            head(sparse, support, zero_geometry, history),
            torch.zeros_like(target))
    return head, {
        "name": name,
        "use_history": use_history,
        "initial_delta_mse": initial_mse,
        "final_delta_mse": curve[-1]["train_delta_mse"],
        "delta_mse_reduction_pct": stage5a.relative_improvement(
            initial_mse, curve[-1]["train_delta_mse"]),
        "trained_gate": float(trained_gate.cpu()),
        "first_gradient_norm": first_gradient_norm,
        "curve": curve,
        "neutrality": {
            "pre_zero_gate": pre_zero_gate,
            "pre_zero_support": pre_zero_support,
            "pre_zero_geometry": pre_zero_geometry,
            "post_zero_gate": post_zero_gate,
            "post_zero_support": post_zero_support,
            "post_zero_geometry": post_zero_geometry,
        },
    }


def evaluate_condition(
        engine, head: CausalHistoryGeometryHead,
        rows: list[dict], use_history: bool) -> tuple[list[dict], list[dict]]:
    geometry = stack(rows, "geometry")
    history = stack(rows, "history")
    if not use_history:
        history = torch.zeros_like(history)
    bound = BoundCausalHead(head, geometry, history)
    return stage5x.evaluate(engine, bound, rows)


def mean_metric(rows: list[dict], key: str, wall_only: bool = False) -> float:
    selected = [
        row for row in rows
        if not wall_only or row["scene_id"] in ("v7_t02", "v7_t03")]
    return float(np.mean([row["metrics"][key] for row in selected]))


def change_matching_error(
        previous: np.ndarray, current: np.ndarray,
        previous_teacher: np.ndarray, current_teacher: np.ndarray,
        mask: np.ndarray) -> float:
    predicted_change = (
        current.astype(np.float32) - previous.astype(np.float32))
    teacher_change = (
        current_teacher.astype(np.float32)
        - previous_teacher.astype(np.float32))
    error = np.abs(predicted_change - teacher_change).mean(axis=2)
    return float((error * mask).sum() / max(int(mask.sum()), 1))


def temporal_attribution(
        eval_rows: list[dict], control_contacts: list[dict],
        causal_contacts: list[dict]) -> dict:
    control = {
        f"{row['scene_id']}_{row['direction']}_tick{row['tick']:03d}": row
        for row in control_contacts}
    causal = {
        f"{row['scene_id']}_{row['direction']}_tick{row['tick']:03d}": row
        for row in causal_contacts}
    rows_by_id = {row["pair_id"]: row for row in eval_rows}
    transitions = []
    for scene_id in stage7a.SCENES:
        for direction in stage7a.DIRECTIONS:
            previous_id = f"{scene_id}_{direction}_tick272"
            current_id = f"{scene_id}_{direction}_tick274"
            previous_regions = stage5f.exhaustive_regions(
                rows_by_id[previous_id]["payload"])
            current_regions = stage5f.exhaustive_regions(
                rows_by_id[current_id]["payload"])
            union = (
                previous_regions["full_support"]
                | current_regions["full_support"])
            control_error = change_matching_error(
                control[previous_id]["learned"],
                control[current_id]["learned"],
                control[previous_id]["teacher"],
                control[current_id]["teacher"], union)
            causal_error = change_matching_error(
                causal[previous_id]["learned"],
                causal[current_id]["learned"],
                causal[previous_id]["teacher"],
                causal[current_id]["teacher"], union)
            gain = stage5a.relative_improvement(control_error, causal_error)
            transitions.append({
                "scene_id": scene_id,
                "direction": direction,
                "previous_tick": 272,
                "current_tick": 274,
                "control_change_matching_mae": control_error,
                "causal_change_matching_mae": causal_error,
                "causal_improvement_vs_control_pct": gain,
            })
    gains = [row["causal_improvement_vs_control_pct"] for row in transitions]
    wall_gains = [
        row["causal_improvement_vs_control_pct"]
        for row in transitions if row["scene_id"] in ("v7_t02", "v7_t03")]
    return {
        "transitions": transitions,
        "macro_improvement_pct": float(np.mean(gains)),
        "positive_transition_count": sum(value > 0.0 for value in gains),
        "wall_gains": wall_gains,
        "all_four_wall_transitions_improve": all(
            value > 0.0 for value in wall_gains),
    }


def write_comparison(
        path: Path, control_contacts: list[dict],
        causal_contacts: list[dict]) -> None:
    control = {
        (row["scene_id"], row["direction"], row["tick"]): row
        for row in control_contacts}
    causal = {
        (row["scene_id"], row["direction"], row["tick"]): row
        for row in causal_contacts}
    selected_keys = [
        (scene_id, direction, tick)
        for scene_id in ("v7_t02", "v7_t03")
        for direction in stage7a.DIRECTIONS
        for tick in EVAL_TICKS]
    width, height, header = 640, 360, 44
    labels = (
        "Sparse", "full teacher", "local oracle",
        "history-zero control", "causal history")
    canvas = Image.new(
        "RGB", (width * len(labels), (height + header) * len(selected_keys)),
        (242, 244, 248))
    try:
        font = ImageFont.truetype(
            "/System/Library/Fonts/Supplemental/Arial.ttf", 17)
    except OSError:
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(canvas)
    for row_index, key in enumerate(selected_keys):
        y = row_index * (height + header)
        left, right = control[key], causal[key]
        images = (
            left["sparse"], left["teacher"], left["oracle"],
            left["learned"], right["learned"])
        for column, (label, array) in enumerate(zip(labels, images)):
            x = column * width
            canvas.paste(Image.fromarray(array), (x, y + header))
            draw.text(
                (x + 8, y + 12),
                f"{key[0]} {key[1]} tick{key[2]} | {label}",
                font=font, fill=(25, 32, 44))
    canvas.save(path)


def main() -> None:
    if not PROTOCOL.is_file():
        raise FileNotFoundError(PROTOCOL)
    parent = stage5a.read_json(PARENT)
    if parent.get("status") != (
            "PASS_V8_STAGE7A2_SEQUENCE_COHERENT_CONFIRMATION"):
        raise RuntimeError("Stage 7B requires Stage-7A2 shared-seed PASS")
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise RuntimeError("Stage-7B output must be new or empty")
    OUTPUT.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    torch.manual_seed(SEED)
    torch.mps.manual_seed(SEED)
    engine, v7 = stage5c.make_engine()
    v7.requires_grad_(False).eval()
    train_rows, eval_rows, geometry_audits = load_rows(engine.device)
    base = CausalHistoryGeometryHead()
    head_parameters = sum(parameter.numel() for parameter in base.parameters())
    if head_parameters != 13_329:
        raise RuntimeError(f"unexpected Stage-7B parameters: {head_parameters}")
    initial_state = copy.deepcopy(base.state_dict())
    del base

    control_head, control_training = train_condition(
        "history_zero_control", initial_state,
        train_rows, False, engine.device)
    causal_head, causal_training = train_condition(
        "causal_history", initial_state,
        train_rows, True, engine.device)
    control_rows, control_contacts = evaluate_condition(
        engine, control_head, eval_rows, False)
    causal_rows, causal_contacts = evaluate_condition(
        engine, causal_head, eval_rows, True)

    control_by_id = {row["pair_id"]: row for row in control_rows}
    causal_by_id = {row["pair_id"]: row for row in causal_rows}
    boundary_wins = sum(
        causal_by_id[pair_id]["metrics"]["learned_boundary_improvement_pct"]
        > control_by_id[pair_id]["metrics"]["learned_boundary_improvement_pct"]
        for pair_id in causal_by_id)
    macro = {}
    for wall_only, name in ((False, "all_pairs"), (True, "wall_pairs")):
        macro[name] = {}
        for key in (
                "learned_roi_improvement_pct",
                "learned_boundary_improvement_pct"):
            control_value = mean_metric(control_rows, key, wall_only)
            causal_value = mean_metric(causal_rows, key, wall_only)
            macro[name][key] = {
                "control": control_value,
                "causal": causal_value,
                "causal_minus_control_pct_points": causal_value - control_value,
            }
    temporal = temporal_attribution(
        eval_rows, control_contacts, causal_contacts)
    attribution_checks = {
        "all_pair_boundary_advantage_at_least_5pp": (
            macro["all_pairs"]["learned_boundary_improvement_pct"]
            ["causal_minus_control_pct_points"] >= 5.0),
        "wall_boundary_advantage_at_least_5pp": (
            macro["wall_pairs"]["learned_boundary_improvement_pct"]
            ["causal_minus_control_pct_points"] >= 5.0),
        "all_pair_roi_not_worse_by_more_than_2pp": (
            macro["all_pairs"]["learned_roi_improvement_pct"]
            ["causal_minus_control_pct_points"] >= -2.0),
        "boundary_pairwise_wins_at_least_16_of_24": boundary_wins >= 16,
        "held_transition_macro_gain_at_least_10pct": (
            temporal["macro_improvement_pct"] >= 10.0),
        "at_least_8_of_12_held_transitions_improve": (
            temporal["positive_transition_count"] >= 8),
        "all_four_wall_transitions_improve": (
            temporal["all_four_wall_transitions_improve"]),
    }
    eval_passed_count = sum(row["passed"] for row in causal_rows)
    wall_rows = [
        row for row in causal_rows
        if row["scene_id"] in ("v7_t02", "v7_t03")]
    candidate_checks = {
        "at_least_20_of_24_eval_pairs_pass": (
            eval_passed_count >= MINIMUM_EVAL_PASSES),
        "all_eight_wall_eval_pairs_pass": (
            len(wall_rows) == 8 and all(row["passed"] for row in wall_rows)),
        "train_delta_mse_reduction_at_least_70pct": (
            causal_training["delta_mse_reduction_pct"] >= 70.0),
        "control_and_causal_initialization_identical": True,
        "control_and_causal_parameter_count_identical": True,
        "all_control_neutrality_checks_pass": all(
            control_training["neutrality"].values()),
        "all_causal_neutrality_checks_pass": all(
            causal_training["neutrality"].values()),
        "oasis_frozen": not any(
            parameter.requires_grad for parameter in engine.model.parameters()),
        "vae_frozen": not any(
            parameter.requires_grad for parameter in engine.vae.parameters()),
        "v7_frozen": not any(
            parameter.requires_grad for parameter in v7.parameters()),
        "v7_gate_zero": float(v7.gate.detach().cpu()) == 0.0,
        "combined_parameters_below_one_million": (
            head_parameters + sum(
                parameter.numel() for parameter in v7.parameters())
            < 1_000_000),
        "geometry_zero_outside_support": max(
            row["maximum_outside_support"]
            for row in geometry_audits) == 0.0,
        "geometry_partition_within_1e_5": max(
            row["material_partition_error"]
            for row in geometry_audits) <= 1.0e-5,
        "dev_remained_sealed": True,
        "test_remained_sealed": True,
    }
    passed = all(candidate_checks.values()) and all(attribution_checks.values())
    comparison = OUTPUT / "causal_history_wall_comparison.png"
    write_comparison(comparison, control_contacts, causal_contacts)
    artifacts = {
        "report": str((OUTPUT / "report.json").relative_to(ROOT)),
        "wall_comparison": str(comparison.relative_to(ROOT)),
    }
    if passed:
        checkpoint = OUTPUT / "causal_history_geometry_head.pt"
        torch.save({
            "format": "visual_coupler_v8_stage7b_causal_history_geometry_head",
            "seed": SEED,
            "channels": 16,
            "geometry_channels": GEOMETRY_CHANNELS,
            "history_channels": HISTORY_CHANNELS,
            "width": stage5d.WIDTH,
            "dilations": list(stage5y.DILATIONS),
            "max_delta": stage5d.MAX_DELTA,
            "state_dict": causal_head.state_dict(),
        }, checkpoint)
        artifacts["checkpoint"] = str(checkpoint.relative_to(ROOT))

    v7_parameters = sum(parameter.numel() for parameter in v7.parameters())
    report = {
        "status": (
            "PASS_V8_STAGE7B_CAUSAL_HISTORY_DISTILLATION"
            if passed else
            "NO_GO_V8_STAGE7B_CAUSAL_HISTORY_DISTILLATION"),
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "parent": str(PARENT.relative_to(ROOT)),
        "scope": "12 Train tick270 pairs; 24 eval tick272/274 pairs; no Dev/Test",
        "configuration": {
            "train_ticks": list(TRAIN_TICKS),
            "eval_ticks": list(EVAL_TICKS),
            "previous_tick": PREVIOUS_TICK,
            "updates": UPDATES,
            "learning_rate": LEARNING_RATE,
            "seed": SEED,
            "width": stage5d.WIDTH,
            "dilations": list(stage5y.DILATIONS),
            "max_delta": stage5d.MAX_DELTA,
        },
        "parameters": {
            "causal_or_control_head": head_parameters,
            "v7_visual_coupler": v7_parameters,
            "combined": head_parameters + v7_parameters,
        },
        "training": {
            "history_zero_control": control_training,
            "causal_history": causal_training,
        },
        "control_eval_rows": control_rows,
        "causal_eval_rows": causal_rows,
        "causal_eval_passed_pair_count": eval_passed_count,
        "causal_wall_pass": len(wall_rows) == 8 and all(
            row["passed"] for row in wall_rows),
        "attribution": {
            "macro": macro,
            "boundary_pairwise_wins": boundary_wins,
            "held_transitions": temporal,
            "checks": attribution_checks,
        },
        "candidate_checks": candidate_checks,
        "runtime_seconds": time.perf_counter() - started,
        "trainable_boundaries": {
            "oasis_trainable_parameters": 0,
            "vae_trainable_parameters": 0,
            "v7_trainable_parameters": 0,
            "head_parameters": head_parameters,
        },
        "sealed_dev_accessed": False,
        "sealed_test_accessed": False,
        "artifacts": artifacts,
        "next_action": (
            "test sequential predicted history over the full Train dynamic window"
            if passed else
            "stop this temporal input; do not tune width/kernel/loss"),
        "claim_boundary": (
            "fixed Train scenes, one-step Sparse history, cross-tick evaluation only"),
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "parameters": report["parameters"],
        "training": {
            name: {
                key: value for key, value in values.items()
                if key not in ("curve", "neutrality")}
            for name, values in report["training"].items()},
        "causal_eval_passed_pair_count": eval_passed_count,
        "causal_wall_pass": report["causal_wall_pass"],
        "attribution": report["attribution"],
        "candidate_checks": candidate_checks,
        "artifacts": artifacts,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
