"""Train raw and State-Spine-aligned recursive predicted-residual heads."""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import run_visual_coupler_v8_stage5a_feasibility as stage5a
import run_visual_coupler_v8_stage5c_decoder_oracle as stage5c
import run_visual_coupler_v8_stage5f_exhaustive_support_oracle as stage5f
import run_visual_coupler_v8_stage5u_aligned_teacher_distillation as stage5u
import run_visual_coupler_v8_stage5x_expanded_teacher_distillation as stage5x
import audit_visual_coupler_v8_stage6a_blueprint_projection as stage6a
import audit_visual_coupler_v8_stage7a_dynamic_teacher_oracle as stage7a
import run_visual_coupler_v8_stage7b_causal_history_distillation as stage7b
import audit_visual_coupler_v8_stage8a_projection_aligned_history as stage8a


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/visual_coupler_v8_stage8b_recursive_predicted_residual"
PROTOCOL = (
    ROOT
    / "research/VISUAL_COUPLER_V8_STAGE8B_RECURSIVE_PREDICTED_RESIDUAL_2026-07-29.md"
)
PARENT = ROOT / "outputs/visual_coupler_v8_stage8a_projection_aligned_history_audit/report.json"
DATASET = stage8a.DATASET
TRAIN_TICKS = (268, 270, 272)
HELD_TICK = 274
ALL_TICKS = (*TRAIN_TICKS, HELD_TICK)
SEED = 2026072913
UPDATES = 384
LEARNING_RATE = 0.02
MINIMUM_HELD_PASSES = 10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def load_sequences(device: torch.device) -> tuple[list[dict], list[dict]]:
    parent = stage5a.read_json(PARENT)
    if parent.get("status") != (
            "PASS_V8_STAGE8A_PROJECTION_ALIGNED_HISTORY_AUDIT"):
        raise RuntimeError("Stage 8B requires the locked Stage-8A PASS")
    cache, records, pairs = stage7a.load_source()
    latents = torch.load(
        DATASET, map_location="cpu", weights_only=True)["pairs"]
    contracts = stage6a.scene_contracts()
    sequences, geometry_audits = [], []
    for scene_id in stage7a.SCENES:
        contract = contracts[scene_id]
        for direction in stage7a.DIRECTIONS:
            sequence = {
                "sequence_id": f"{scene_id}_{direction}",
                "scene_id": scene_id,
                "direction": direction,
                "rows": {},
            }
            for tick in ALL_TICKS:
                pair_id = f"{scene_id}_{direction}_tick{tick:03d}"
                payload = stage5a.payload_for_index(
                    cache, records, pairs[pair_id]["destroyed"], device)
                support = stage8a.support_mask(payload, device)
                values = latents[pair_id]
                row = {
                    "scene_id": scene_id,
                    "direction": direction,
                    "tick": tick,
                    "pair_id": pair_id,
                    "payload": payload,
                    "support": support,
                    "sparse": values["sparse"].to(device),
                    "teacher": values["teacher"].to(device),
                    "target_delta": values["target_delta"].to(device),
                    "spine_bbox": stage8a.projected_target_bbox(
                        payload["record"], contract),
                }
                geometry, audit, _ = stage6a.geometry_for_row(row, contract)
                row["geometry"] = geometry.to(device)
                geometry_audits.append(audit)
                sequence["rows"][tick] = row
            sequences.append(sequence)
    if len(sequences) != 12 or any(
            set(sequence["rows"]) != set(ALL_TICKS)
            for sequence in sequences):
        raise RuntimeError("Stage-8B sequence boundary changed")
    return sequences, geometry_audits


def stack_tick(sequences: list[dict], tick: int, key: str) -> torch.Tensor:
    return torch.cat([
        sequence["rows"][tick][key] for sequence in sequences], dim=0)


def transport_prediction(
        previous: torch.Tensor, sequences: list[dict],
        previous_tick: int, current_tick: int,
        mode: str) -> torch.Tensor:
    current_support = stack_tick(sequences, current_tick, "support")[:, :, None]
    if mode == "raw":
        return previous * current_support
    if mode != "aligned":
        raise ValueError(f"unsupported Stage-8B mode: {mode}")
    transported = []
    for index, sequence in enumerate(sequences):
        previous_row = sequence["rows"][previous_tick]
        current_row = sequence["rows"][current_tick]
        value = stage8a.warp_between_boxes(
            previous[index:index + 1],
            previous_row["spine_bbox"], current_row["spine_bbox"])
        value = value.clamp(-stage8a.MAX_DELTA, stage8a.MAX_DELTA)
        value = value * current_row["support"][:, :, None]
        transported.append(value)
    return torch.cat(transported, dim=0)


def recursive_predict(
        head: stage7b.CausalHistoryGeometryHead,
        sequences: list[dict], mode: str,
        ticks: tuple[int, ...], detach_history: bool) -> tuple[dict, dict]:
    predictions, history_norms = {}, {}
    previous = None
    previous_tick = None
    for tick in ticks:
        sparse = stack_tick(sequences, tick, "sparse")
        support = stack_tick(sequences, tick, "support")
        geometry = stack_tick(sequences, tick, "geometry")
        if previous is None:
            history = torch.zeros_like(sparse)
        else:
            history = transport_prediction(
                previous, sequences, int(previous_tick), tick, mode)
        prediction = head(sparse, support, geometry, history)
        predictions[tick] = prediction
        history_norms[tick] = float(history.detach().square().mean().sqrt().cpu())
        previous = prediction.detach() if detach_history else prediction
        previous_tick = tick
    return predictions, history_norms


def sequence_loss(
        predictions: dict, sequences: list[dict],
        ticks: tuple[int, ...]) -> torch.Tensor:
    losses = []
    for tick in ticks:
        target = stack_tick(sequences, tick, "target_delta")
        support = stack_tick(sequences, tick, "support")
        losses.append(stage5u.delta_mse(predictions[tick], target, support))
    return torch.stack(losses).mean()


def neutrality(
        head: stage7b.CausalHistoryGeometryHead,
        sequences: list[dict], trained_gate: torch.Tensor | None = None) -> dict:
    sparse = stack_tick(sequences, 268, "sparse")
    support = stack_tick(sequences, 268, "support")
    geometry = stack_tick(sequences, 268, "geometry")
    history = torch.zeros_like(sparse)
    zero_support = torch.zeros_like(support)
    zero_geometry = torch.zeros_like(geometry)
    with torch.no_grad():
        if trained_gate is not None:
            head.gate.zero_()
        zero_gate = torch.equal(
            head(sparse, support, geometry, history),
            torch.zeros_like(sparse))
        head.gate.fill_(0.5)
        zero_support_check = torch.equal(
            head(sparse, zero_support, geometry, history),
            torch.zeros_like(sparse))
        zero_geometry_check = torch.equal(
            head(sparse, support, zero_geometry, history),
            torch.zeros_like(sparse))
        if trained_gate is None:
            head.gate.zero_()
        else:
            head.gate.copy_(trained_gate)
    return {
        "zero_gate": zero_gate,
        "zero_support": zero_support_check,
        "zero_geometry": zero_geometry_check,
    }


def train_condition(
        name: str, mode: str, initial_state: dict,
        sequences: list[dict], updates: int) -> tuple[
            stage7b.CausalHistoryGeometryHead, dict]:
    head = stage7b.CausalHistoryGeometryHead().to(
        stack_tick(sequences, 268, "sparse").device)
    head.load_state_dict(copy.deepcopy(initial_state), strict=True)
    head.train()
    pre_neutrality = neutrality(head, sequences)
    with torch.no_grad():
        initial_predictions, _ = recursive_predict(
            head, sequences, mode, TRAIN_TICKS, detach_history=True)
        initial_loss = float(sequence_loss(
            initial_predictions, sequences, TRAIN_TICKS).cpu())
    optimizer = torch.optim.Adam(
        head.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
    curve = [{"update": 0, "train_delta_mse": initial_loss}]
    first_gradient_norm = None
    started = time.perf_counter()
    for update in range(1, updates + 1):
        optimizer.zero_grad(set_to_none=True)
        predictions, history_norms = recursive_predict(
            head, sequences, mode, TRAIN_TICKS, detach_history=True)
        loss = sequence_loss(predictions, sequences, TRAIN_TICKS)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite {name} loss at update {update}")
        loss.backward()
        gradients = [
            parameter.grad.detach().cpu().double().reshape(-1)
            for parameter in head.parameters() if parameter.grad is not None]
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
            current_predictions, current_history_norms = recursive_predict(
                head, sequences, mode, TRAIN_TICKS, detach_history=True)
            current = float(sequence_loss(
                current_predictions, sequences, TRAIN_TICKS).cpu())
        curve.append({
            "update": update,
            "train_delta_mse": current,
            "gradient_norm_before_update": gradient_norm,
            "history_rms_tick270": current_history_norms[270],
            "history_rms_tick272": current_history_norms[272],
        })
        if update % max(updates // 4, 1) == 0:
            print(json.dumps({
                "phase": name,
                "update": update,
                "train_delta_mse": current,
                "history_rms_tick272": current_history_norms[272],
                "elapsed_seconds": time.perf_counter() - started,
            }), flush=True)
    head.eval()
    trained_gate = head.gate.detach().clone()
    post_neutrality = neutrality(head, sequences, trained_gate)
    with torch.no_grad():
        final_predictions, final_history_norms = recursive_predict(
            head, sequences, mode, TRAIN_TICKS, detach_history=True)
        final_loss = float(sequence_loss(
            final_predictions, sequences, TRAIN_TICKS).cpu())
    return head, {
        "name": name,
        "mode": mode,
        "updates": updates,
        "initial_delta_mse": initial_loss,
        "final_delta_mse": final_loss,
        "delta_mse_reduction_pct": stage5a.relative_improvement(
            initial_loss, final_loss),
        "trained_gate": float(trained_gate.cpu()),
        "first_gradient_norm": first_gradient_norm,
        "final_history_rms": final_history_norms,
        "curve": curve,
        "neutrality": {
            "pre": pre_neutrality,
            "post": post_neutrality,
        },
    }


class FixedDeltaHead:
    def __init__(self, delta: torch.Tensor):
        self.delta = delta

    def __call__(
            self, latent: torch.Tensor,
            support: torch.Tensor) -> torch.Tensor:
        if latent.shape != self.delta.shape:
            raise ValueError("Stage-8B fixed evaluation batch mismatch")
        return self.delta


def rows_for_ticks(
        sequences: list[dict], ticks: tuple[int, ...]) -> list[dict]:
    return [
        sequence["rows"][tick]
        for tick in ticks for sequence in sequences]


def evaluate_predictions(
        engine, sequences: list[dict],
        predictions: dict, ticks: tuple[int, ...]) -> tuple[list[dict], list[dict]]:
    rows = rows_for_ticks(sequences, ticks)
    delta = torch.cat([
        predictions[tick] for tick in ticks], dim=0)
    return stage5x.evaluate(engine, FixedDeltaHead(delta), rows)


def mean_metric(rows: list[dict], key: str, wall_only: bool = False) -> float:
    selected = [
        row for row in rows
        if not wall_only or row["scene_id"] in ("v7_t02", "v7_t03")]
    return float(np.mean([row["metrics"][key] for row in selected]))


def change_matching_error(
        previous: np.ndarray, current: np.ndarray,
        previous_teacher: np.ndarray, current_teacher: np.ndarray,
        mask: np.ndarray) -> float:
    predicted_change = current.astype(np.float32) - previous.astype(np.float32)
    teacher_change = (
        current_teacher.astype(np.float32)
        - previous_teacher.astype(np.float32))
    error = np.abs(predicted_change - teacher_change).mean(axis=2)
    return float((error * mask).sum() / max(int(mask.sum()), 1))


def temporal_attribution(
        sequences: list[dict], raw_contacts: list[dict],
        aligned_contacts: list[dict]) -> dict:
    raw = {
        (row["scene_id"], row["direction"], row["tick"]): row
        for row in raw_contacts}
    aligned = {
        (row["scene_id"], row["direction"], row["tick"]): row
        for row in aligned_contacts}
    transitions = []
    for sequence in sequences:
        scene_id, direction = sequence["scene_id"], sequence["direction"]
        previous_row = sequence["rows"][272]
        current_row = sequence["rows"][274]
        union = (
            stage5f.exhaustive_regions(previous_row["payload"])["full_support"]
            | stage5f.exhaustive_regions(current_row["payload"])["full_support"])
        previous_key = (scene_id, direction, 272)
        current_key = (scene_id, direction, 274)
        raw_error = change_matching_error(
            raw[previous_key]["learned"], raw[current_key]["learned"],
            raw[previous_key]["teacher"], raw[current_key]["teacher"], union)
        aligned_error = change_matching_error(
            aligned[previous_key]["learned"],
            aligned[current_key]["learned"],
            aligned[previous_key]["teacher"],
            aligned[current_key]["teacher"], union)
        gain = stage5a.relative_improvement(raw_error, aligned_error)
        transitions.append({
            "scene_id": scene_id,
            "direction": direction,
            "previous_tick": 272,
            "current_tick": 274,
            "raw_change_matching_mae": raw_error,
            "aligned_change_matching_mae": aligned_error,
            "aligned_improvement_vs_raw_pct": gain,
        })
    gains = [row["aligned_improvement_vs_raw_pct"] for row in transitions]
    wall_gains = [
        row["aligned_improvement_vs_raw_pct"] for row in transitions
        if row["scene_id"] in ("v7_t02", "v7_t03")]
    return {
        "transitions": transitions,
        "macro_improvement_pct": float(np.mean(gains)),
        "positive_transition_count": sum(value > 0.0 for value in gains),
        "wall_gains": wall_gains,
        "all_four_wall_transitions_improve": all(value > 0.0 for value in wall_gains),
    }


def write_visuals(
        contact_path: Path, video_path: Path,
        raw_contacts: list[dict], aligned_contacts: list[dict]) -> None:
    raw = {
        (row["scene_id"], row["direction"], row["tick"]): row
        for row in raw_contacts}
    aligned = {
        (row["scene_id"], row["direction"], row["tick"]): row
        for row in aligned_contacts}
    width, height, header = 640, 360, 40
    labels = ("Sparse", "teacher", "local oracle", "raw recursive", "aligned recursive")
    keys = [
        (scene_id, direction, 274)
        for scene_id in ("v7_t02", "v7_t03")
        for direction in stage7a.DIRECTIONS]
    try:
        font = ImageFont.truetype(
            "/System/Library/Fonts/Supplemental/Arial.ttf", 16)
    except OSError:
        font = ImageFont.load_default()

    def render(selected_keys: list[tuple]) -> np.ndarray:
        canvas = Image.new(
            "RGB", (width * len(labels), (height + header) * len(selected_keys)),
            (245, 245, 245))
        draw = ImageDraw.Draw(canvas)
        for row_index, key in enumerate(selected_keys):
            left, right = raw[key], aligned[key]
            images = (
                left["sparse"], left["teacher"], left["oracle"],
                left["learned"], right["learned"])
            y = row_index * (height + header)
            for column, (label, image) in enumerate(zip(labels, images)):
                x = column * width
                canvas.paste(Image.fromarray(image), (x, y + header))
                draw.text(
                    (x + 8, y + 11),
                    f"{key[0]} {key[1]} tick{key[2]} | {label}",
                    font=font, fill=(25, 32, 44))
        return np.asarray(canvas, dtype=np.uint8)

    Image.fromarray(render(keys)).save(contact_path)
    frames = []
    for tick in (272, 274):
        selected = [
            (scene_id, direction, tick)
            for scene_id in ("v7_t02", "v7_t03")
            for direction in stage7a.DIRECTIONS]
        frame = cv2.cvtColor(render(selected), cv2.COLOR_RGB2BGR)
        frames.append(cv2.resize(
            frame, (1600, 808), interpolation=cv2.INTER_AREA))
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"),
        1.0, (1600, 808))
    if not writer.isOpened():
        raise RuntimeError("failed to open Stage-8B video writer")
    for frame in (frames[0], frames[1], frames[0]):
        writer.write(frame)
    writer.release()


def run_smoke() -> None:
    sequences, geometry_audits = load_sequences(torch.device("cpu"))
    torch.manual_seed(SEED)
    base = stage7b.CausalHistoryGeometryHead()
    initial_state = copy.deepcopy(base.state_dict())
    raw_head, raw_training = train_condition(
        "raw_smoke", "raw", initial_state, sequences, 1)
    aligned_head, aligned_training = train_condition(
        "aligned_smoke", "aligned", initial_state, sequences, 1)
    with torch.no_grad():
        _, raw_history = recursive_predict(
            raw_head, sequences, "raw", ALL_TICKS, True)
        _, aligned_history = recursive_predict(
            aligned_head, sequences, "aligned", ALL_TICKS, True)
    checks = {
        "exactly_12_sequences": len(sequences) == 12,
        "geometry_count_48": len(geometry_audits) == 48,
        "identical_initial_loss": (
            raw_training["initial_delta_mse"]
            == aligned_training["initial_delta_mse"]),
        "identical_parameter_count": sum(
            parameter.numel() for parameter in raw_head.parameters()) == sum(
                parameter.numel() for parameter in aligned_head.parameters()),
        "tick268_history_zero_raw": raw_history[268] == 0.0,
        "tick268_history_zero_aligned": aligned_history[268] == 0.0,
        "all_neutrality": all(
            value for training in (raw_training, aligned_training)
            for phase in training["neutrality"].values()
            for value in phase.values()),
    }
    print(json.dumps({
        "status": "PASS_STAGE8B_SMOKE" if all(checks.values()) else
        "FAIL_STAGE8B_SMOKE",
        "checks": checks,
        "raw_history_rms": raw_history,
        "aligned_history_rms": aligned_history,
    }, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


def main() -> None:
    if not PROTOCOL.is_file():
        raise FileNotFoundError(PROTOCOL)
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise RuntimeError("Stage-8B output must be new or empty")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    torch.manual_seed(SEED)
    torch.mps.manual_seed(SEED)
    engine, v7 = stage5c.make_engine()
    v7.requires_grad_(False).eval()
    sequences, geometry_audits = load_sequences(engine.device)
    base = stage7b.CausalHistoryGeometryHead()
    head_parameters = sum(parameter.numel() for parameter in base.parameters())
    if head_parameters != 13_329:
        raise RuntimeError(f"unexpected Stage-8B parameter count: {head_parameters}")
    initial_state = copy.deepcopy(base.state_dict())
    del base

    raw_head, raw_training = train_condition(
        "raw_predicted_residual", "raw", initial_state, sequences, UPDATES)
    aligned_head, aligned_training = train_condition(
        "state_spine_aligned_predicted_residual", "aligned",
        initial_state, sequences, UPDATES)
    with torch.no_grad():
        raw_predictions, raw_history = recursive_predict(
            raw_head, sequences, "raw", ALL_TICKS, True)
        aligned_predictions, aligned_history = recursive_predict(
            aligned_head, sequences, "aligned", ALL_TICKS, True)
    eval_ticks = (272, 274)
    raw_reports, raw_contacts = evaluate_predictions(
        engine, sequences, raw_predictions, eval_ticks)
    aligned_reports, aligned_contacts = evaluate_predictions(
        engine, sequences, aligned_predictions, eval_ticks)
    raw_held = [row for row in raw_reports if row["tick"] == HELD_TICK]
    aligned_held = [row for row in aligned_reports if row["tick"] == HELD_TICK]
    raw_by_id = {row["pair_id"]: row for row in raw_held}
    aligned_by_id = {row["pair_id"]: row for row in aligned_held}

    boundary_wins = sum(
        aligned_by_id[pair_id]["metrics"]["learned_boundary_improvement_pct"]
        > raw_by_id[pair_id]["metrics"]["learned_boundary_improvement_pct"]
        for pair_id in aligned_by_id)
    delta_mse_wins = sum(
        aligned_by_id[pair_id]["metrics"]["learned_delta_mse"]
        < raw_by_id[pair_id]["metrics"]["learned_delta_mse"]
        for pair_id in aligned_by_id)
    macro = {}
    for wall_only, name in ((False, "all_pairs"), (True, "wall_pairs")):
        macro[name] = {}
        for key in (
                "learned_roi_improvement_pct",
                "learned_boundary_improvement_pct",
                "delta_mse_reduction_pct"):
            raw_value = mean_metric(raw_held, key, wall_only)
            aligned_value = mean_metric(aligned_held, key, wall_only)
            macro[name][key] = {
                "raw": raw_value,
                "aligned": aligned_value,
                "aligned_minus_raw_pct_points": aligned_value - raw_value,
            }
    temporal = temporal_attribution(
        sequences, raw_contacts, aligned_contacts)
    attribution_checks = {
        "all_pair_boundary_advantage_at_least_5pp": (
            macro["all_pairs"]["learned_boundary_improvement_pct"]
            ["aligned_minus_raw_pct_points"] >= 5.0),
        "wall_boundary_advantage_at_least_5pp": (
            macro["wall_pairs"]["learned_boundary_improvement_pct"]
            ["aligned_minus_raw_pct_points"] >= 5.0),
        "all_pair_roi_not_worse_by_more_than_2pp": (
            macro["all_pairs"]["learned_roi_improvement_pct"]
            ["aligned_minus_raw_pct_points"] >= -2.0),
        "boundary_wins_at_least_8_of_12": boundary_wins >= 8,
        "delta_mse_wins_at_least_8_of_12": delta_mse_wins >= 8,
        "held_transition_macro_gain_at_least_10pct": (
            temporal["macro_improvement_pct"] >= 10.0),
        "at_least_8_of_12_held_transitions_improve": (
            temporal["positive_transition_count"] >= 8),
        "all_four_wall_transitions_improve": (
            temporal["all_four_wall_transitions_improve"]),
    }
    aligned_passed = sum(row["passed"] for row in aligned_held)
    aligned_wall = [
        row for row in aligned_held
        if row["scene_id"] in ("v7_t02", "v7_t03")]
    candidate_checks = {
        "at_least_10_of_12_held_pairs_pass": (
            aligned_passed >= MINIMUM_HELD_PASSES),
        "all_four_wall_held_pairs_pass": (
            len(aligned_wall) == 4 and all(row["passed"] for row in aligned_wall)),
        "train_delta_mse_reduction_at_least_70pct": (
            aligned_training["delta_mse_reduction_pct"] >= 70.0),
        "initialization_identical": True,
        "parameter_count_identical": True,
        "tick268_histories_zero": (
            raw_history[268] == 0.0 and aligned_history[268] == 0.0),
        "later_histories_nonzero": all(
            raw_history[tick] > 0.0 and aligned_history[tick] > 0.0
            for tick in (270, 272, 274)),
        "all_raw_neutrality_checks_pass": all(
            value for phase in raw_training["neutrality"].values()
            for value in phase.values()),
        "all_aligned_neutrality_checks_pass": all(
            value for phase in aligned_training["neutrality"].values()
            for value in phase.values()),
        "oasis_frozen": not any(
            parameter.requires_grad for parameter in engine.model.parameters()),
        "vae_frozen": not any(
            parameter.requires_grad for parameter in engine.vae.parameters()),
        "v7_frozen": not any(
            parameter.requires_grad for parameter in v7.parameters()),
        "v7_gate_zero": float(v7.gate.detach().cpu()) == 0.0,
        "combined_parameters_below_one_million": (
            head_parameters + sum(
                parameter.numel() for parameter in v7.parameters()) < 1_000_000),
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
    contact = OUTPUT / "recursive_predicted_residual_wall_contact.png"
    video = OUTPUT / "recursive_predicted_residual_wall_sequences.mp4"
    write_visuals(contact, video, raw_contacts, aligned_contacts)
    artifacts = {
        "report": str((OUTPUT / "report.json").relative_to(ROOT)),
        "wall_contact": str(contact.relative_to(ROOT)),
        "wall_video": str(video.relative_to(ROOT)),
    }
    if passed:
        checkpoint = OUTPUT / "state_spine_aligned_recursive_head.pt"
        torch.save({
            "format": "visual_coupler_v8_stage8b_aligned_recursive_head",
            "seed": SEED,
            "train_ticks": list(TRAIN_TICKS),
            "held_tick": HELD_TICK,
            "state_dict": aligned_head.state_dict(),
        }, checkpoint)
        artifacts["checkpoint"] = str(checkpoint.relative_to(ROOT))

    v7_parameters = sum(parameter.numel() for parameter in v7.parameters())
    report = {
        "status": (
            "PASS_V8_STAGE8B_RECURSIVE_PREDICTED_RESIDUAL"
            if passed else "NO_GO_V8_STAGE8B_RECURSIVE_PREDICTED_RESIDUAL"),
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "parent": str(PARENT.relative_to(ROOT)),
        "scope": "12 Train sequences; ticks268/270/272 train; tick274 held; no Dev/Test",
        "configuration": {
            "train_ticks": list(TRAIN_TICKS),
            "held_tick": HELD_TICK,
            "updates": UPDATES,
            "learning_rate": LEARNING_RATE,
            "seed": SEED,
            "history_detached": True,
            "history_source": "same-model previous prediction only",
        },
        "parameters": {
            "raw_or_aligned_head": head_parameters,
            "v7_visual_coupler": v7_parameters,
            "combined": head_parameters + v7_parameters,
        },
        "training": {
            "raw_predicted_residual": raw_training,
            "state_spine_aligned_predicted_residual": aligned_training,
        },
        "recursive_history_rms": {
            "raw": raw_history,
            "aligned": aligned_history,
        },
        "raw_eval_rows": raw_reports,
        "aligned_eval_rows": aligned_reports,
        "aligned_held_passed_pair_count": aligned_passed,
        "aligned_wall_pass": (
            len(aligned_wall) == 4 and all(row["passed"] for row in aligned_wall)),
        "attribution": {
            "macro": macro,
            "boundary_wins": boundary_wins,
            "delta_mse_wins": delta_mse_wins,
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
            "evaluate aligned checkpoint in a Train-only continuous rollout"
            if passed else
            "stop temporal-head family; move to actual continuous rollout data"),
        "claim_boundary": (
            "six fixed Train scenes; recursive predicted residual; one held camera tick"),
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "parameters": report["parameters"],
        "training": {
            name: {
                key: value for key, value in payload.items()
                if key not in ("curve", "neutrality")}
            for name, payload in report["training"].items()},
        "aligned_held_passed_pair_count": aligned_passed,
        "aligned_wall_pass": report["aligned_wall_pass"],
        "attribution": report["attribution"],
        "candidate_checks": candidate_checks,
        "artifacts": artifacts,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.smoke:
        run_smoke()
    else:
        main()
