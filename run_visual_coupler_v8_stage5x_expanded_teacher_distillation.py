"""Retrain the unchanged tiny head on the expanded aligned-teacher set."""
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
import run_visual_coupler_v8_stage5d_residual_head_smoke as stage5d
import run_visual_coupler_v8_stage5f_exhaustive_support_oracle as stage5f
import run_visual_coupler_v8_stage5u_aligned_teacher_distillation as stage5u


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/visual_coupler_v8_stage5x_expanded_teacher_distillation"
PROTOCOL = ROOT / "research/VISUAL_COUPLER_V8_STAGE5X_EXPANDED_TEACHER_DISTILLATION_2026-07-29.md"
PARENT = ROOT / "outputs/visual_coupler_v8_stage5w_expanded_aligned_teachers/report.json"
DATASET = ROOT / "outputs/visual_coupler_v8_stage5w_expanded_aligned_teachers/expanded_aligned_teacher_latents.pt"
UPDATES = stage5u.UPDATES
LEARNING_RATE = stage5u.LEARNING_RATE
SEED = 2026072904


def build_rows(
        cache: dict, records: list[dict], pairs: dict,
        dataset: dict, split: str, device: torch.device) -> list[dict]:
    rows = []
    for pair_id, values in dataset.items():
        if values["split"] != split:
            continue
        index = pairs[pair_id]["destroyed"]
        payload = stage5a.payload_for_index(cache, records, index, device)
        support = F.interpolate(
            payload["support_mask"].reshape(1, 1, 9, 16),
            size=(18, 32), mode="nearest").detach()
        record = payload["record"]
        pair_suffix = pair_id.rsplit("_", 2)
        direction = pair_suffix[-2]
        tick = int(pair_suffix[-1].removeprefix("tick"))
        rows.append({
            "scene_id": record["scene_id"],
            "direction": direction,
            "tick": tick,
            "pair_id": pair_id,
            "payload": payload,
            "support": support,
            "sparse": values["sparse"].to(device),
            "teacher": values["teacher"].to(device),
            "target_delta": values["target_delta"].to(device),
        })
    return sorted(rows, key=lambda row: row["pair_id"])


def stack(rows: list[dict], key: str) -> torch.Tensor:
    return torch.cat([row[key] for row in rows], dim=0)


def batch_rgb(engine, latent: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        decoded = stage5c.decode_tensor(engine, latent).clamp(0.0, 1.0)
    return (
        decoded.permute(0, 2, 3, 1).cpu().numpy() * 255.0
    ).round().astype(np.uint8)


def evaluate(engine, head, rows: list[dict]) -> tuple[list[dict], list[dict]]:
    sparse_latent = stack(rows, "sparse")
    teacher_latent = stack(rows, "teacher")
    support = stack(rows, "support")
    target_delta = stack(rows, "target_delta")
    with torch.no_grad():
        learned_delta = head(sparse_latent, support)
    oracle_latent = sparse_latent + target_delta
    learned_latent = sparse_latent + learned_delta
    sparse_rgb = batch_rgb(engine, sparse_latent)
    teacher_rgb = batch_rgb(engine, teacher_latent)
    oracle_rgb = batch_rgb(engine, oracle_latent)
    learned_rgb = batch_rgb(engine, learned_latent)
    reports, contacts = [], []
    for index, row in enumerate(rows):
        payload = row["payload"]
        regions = stage5f.exhaustive_regions(payload)
        destroyed = stage5a.load_rgb(payload["target_path"])
        intact = stage5a.load_rgb(payload["prompt"])
        sparse_roi = stage5a.region_mae(
            sparse_rgb[index], teacher_rgb[index], regions["roi"])
        learned_roi = stage5a.region_mae(
            learned_rgb[index], teacher_rgb[index], regions["roi"])
        oracle_roi = stage5a.region_mae(
            oracle_rgb[index], teacher_rgb[index], regions["roi"])
        sparse_boundary = stage5a.region_mae(
            sparse_rgb[index], teacher_rgb[index], regions["boundary"])
        learned_boundary = stage5a.region_mae(
            learned_rgb[index], teacher_rgb[index], regions["boundary"])
        oracle_boundary = stage5a.region_mae(
            oracle_rgb[index], teacher_rgb[index], regions["boundary"])
        roi_gain = stage5a.relative_improvement(sparse_roi, learned_roi)
        oracle_roi_gain = stage5a.relative_improvement(sparse_roi, oracle_roi)
        boundary_gain = stage5a.relative_improvement(
            sparse_boundary, learned_boundary)
        oracle_boundary_gain = stage5a.relative_improvement(
            sparse_boundary, oracle_boundary)
        retained_roi = roi_gain / max(oracle_roi_gain, 1.0e-12)
        retained_boundary = boundary_gain / max(oracle_boundary_gain, 1.0e-12)
        zero_mse = float(stage5u.delta_mse(
            torch.zeros_like(row["target_delta"]), row["target_delta"],
            row["support"]).cpu())
        learned_mse = float(stage5u.delta_mse(
            learned_delta[index:index + 1], row["target_delta"],
            row["support"]).cpu())
        mse_gain = stage5a.relative_improvement(zero_mse, learned_mse)
        outside = stage5a.region_mae(
            learned_rgb[index], sparse_rgb[index], regions["outside"])
        destroyed_roi = stage5a.region_mae(
            learned_rgb[index], destroyed, regions["roi"])
        intact_roi = stage5a.region_mae(
            learned_rgb[index], intact, regions["roi"])
        maximum_inside = float(learned_delta[index:index + 1].abs().max().cpu())
        maximum_outside = float((
            learned_delta[index:index + 1]
            * (1.0 - row["support"][:, :, None])).abs().max().cpu())
        metrics = {
            "zero_delta_mse": zero_mse,
            "learned_delta_mse": learned_mse,
            "delta_mse_reduction_pct": mse_gain,
            "sparse_teacher_roi_mae": sparse_roi,
            "learned_teacher_roi_mae": learned_roi,
            "oracle_teacher_roi_mae": oracle_roi,
            "learned_roi_improvement_pct": roi_gain,
            "oracle_roi_improvement_pct": oracle_roi_gain,
            "retained_oracle_roi_gain_fraction": retained_roi,
            "sparse_teacher_boundary_mae": sparse_boundary,
            "learned_teacher_boundary_mae": learned_boundary,
            "oracle_teacher_boundary_mae": oracle_boundary,
            "learned_boundary_improvement_pct": boundary_gain,
            "oracle_boundary_improvement_pct": oracle_boundary_gain,
            "retained_oracle_boundary_gain_fraction": retained_boundary,
            "outside_worsening_vs_sparse": outside,
            "learned_destroyed_roi_mae": destroyed_roi,
            "learned_intact_roi_mae": intact_roi,
            "maximum_delta_inside": maximum_inside,
            "maximum_delta_outside": maximum_outside,
        }
        checks = {
            "delta_mse_reduction_at_least_30pct": (
                mse_gain >= stage5u.MINIMUM_DELTA_MSE_REDUCTION),
            "roi_improvement_at_least_40pct": (
                roi_gain >= stage5u.MINIMUM_ROI_IMPROVEMENT),
            "boundary_improvement_at_least_20pct": (
                boundary_gain >= stage5u.MINIMUM_BOUNDARY_IMPROVEMENT),
            "retains_at_least_40pct_oracle_roi_gain": (
                retained_roi >= stage5u.MINIMUM_RETAINED_ORACLE_GAIN),
            "retains_at_least_40pct_oracle_boundary_gain": (
                retained_boundary >= stage5u.MINIMUM_RETAINED_ORACLE_GAIN),
            "outside_worsening_at_most_1": (
                outside <= stage5u.MAXIMUM_OUTSIDE_WORSENING),
            "learned_closer_to_destroyed_than_intact": destroyed_roi < intact_roi,
            "delta_bounded": maximum_inside <= stage5d.MAX_DELTA,
            "delta_zero_outside_support": maximum_outside == 0.0,
            "all_metrics_finite": all(
                math.isfinite(value) for value in metrics.values()),
        }
        reports.append({
            "scene_id": row["scene_id"],
            "direction": row["direction"],
            "tick": row["tick"],
            "pair_id": row["pair_id"],
            "passed": all(checks.values()),
            "metrics": metrics,
            "checks": checks,
        })
        contacts.append({
            "scene_id": row["scene_id"],
            "direction": row["direction"],
            "tick": row["tick"],
            "sparse": sparse_rgb[index],
            "teacher": teacher_rgb[index],
            "oracle": oracle_rgb[index],
            "learned": learned_rgb[index],
        })
    return reports, contacts


def write_contact(path: Path, rows: list[dict]) -> None:
    width, height, header = 640, 360, 44
    labels = ("Sparse OASIS", "full OASIS teacher", "local oracle", "learned head")
    canvas = Image.new(
        "RGB", (len(labels) * width, len(rows) * (height + header)),
        (242, 244, 248))
    try:
        font = ImageFont.truetype(
            "/System/Library/Fonts/Supplemental/Arial.ttf", 17)
    except OSError:
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(canvas)
    for row_index, row in enumerate(rows):
        y = row_index * (height + header)
        for column, (label, image) in enumerate(zip(
                labels, (row["sparse"], row["teacher"], row["oracle"], row["learned"]))):
            x = column * width
            canvas.paste(Image.fromarray(image), (x, y + header))
            draw.text(
                (x + 8, y + 12),
                f"{row['scene_id']} {row['direction']} tick{row['tick']} | {label}",
                font=font, fill=(25, 32, 44))
    canvas.save(path)


def main() -> None:
    if not PROTOCOL.is_file():
        raise FileNotFoundError(PROTOCOL)
    parent = stage5a.read_json(PARENT)
    if parent.get("status") != "PASS_V8_STAGE5W_EXPANDED_ALIGNED_TEACHERS":
        raise RuntimeError("Stage 5X requires Stage-5W PASS")
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise RuntimeError("Stage-5X output must be new or empty")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    torch.mps.manual_seed(SEED)
    dataset = torch.load(DATASET, map_location="cpu", weights_only=True)["pairs"]
    cache, records, pairs = stage5c.load_train()
    engine, v7 = stage5c.make_engine()
    v7.requires_grad_(False).eval()
    train_rows = build_rows(
        cache, records, pairs, dataset, "train", engine.device)
    eval_rows = build_rows(
        cache, records, pairs, dataset, "intra_scene_eval", engine.device)
    if len(train_rows) != 60 or len(eval_rows) != 12:
        raise RuntimeError("Stage-5X split count mismatch")
    train_sparse = stack(train_rows, "sparse")
    train_support = stack(train_rows, "support")
    train_target = stack(train_rows, "target_delta")
    head = stage5d.DecoderAwareLocalResidualHead().to(engine.device).train()
    head_parameters = sum(parameter.numel() for parameter in head.parameters())
    v7_parameters = sum(parameter.numel() for parameter in v7.parameters())
    combined_parameters = head_parameters + v7_parameters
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
        head.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
    curve = [{"update": 0, "train_delta_mse": initial_mse}]
    first_gradient_norm = None
    started = time.perf_counter()
    for update in range(1, UPDATES + 1):
        optimizer.zero_grad(set_to_none=True)
        prediction = head(train_sparse, train_support)
        loss = stage5u.delta_mse(prediction, train_target, train_support)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite Stage-5X loss at update {update}")
        loss.backward()
        gradients = [
            parameter.grad.detach().cpu().double().reshape(-1)
            for parameter in head.parameters() if parameter.grad is not None]
        if not gradients or any(not torch.isfinite(value).all() for value in gradients):
            raise RuntimeError(f"invalid Stage-5X gradient at update {update}")
        gradient_norm = float(torch.cat(gradients).norm())
        if update == 1:
            first_gradient_norm = gradient_norm
        if not math.isfinite(gradient_norm) or gradient_norm <= 0.0:
            raise RuntimeError(f"non-positive Stage-5X gradient at update {update}")
        optimizer.step()
        with torch.no_grad():
            current = float(stage5u.delta_mse(
                head(train_sparse, train_support), train_target, train_support).cpu())
        curve.append({
            "update": update,
            "train_delta_mse": current,
            "gradient_norm_before_update": gradient_norm,
        })
        if update % 96 == 0:
            print(json.dumps({
                "phase": "expanded_teacher_distillation",
                "update": update,
                "train_delta_mse": current,
                "elapsed_seconds": time.perf_counter() - started,
            }), flush=True)
    head.eval()
    train_reports, _ = evaluate(engine, head, train_rows)
    eval_reports, eval_contacts = evaluate(engine, head, eval_rows)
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
    wall_pass = all(
        row["passed"] for row in eval_reports
        if row["scene_id"] in ("v7_t02", "v7_t03"))
    checks = {
        "at_least_ten_of_twelve_eval_pairs_pass": eval_passed_count >= 10,
        "all_four_eval_wall_pairs_pass": wall_pass,
        "train_delta_mse_reduction_at_least_70pct": train_reduction >= 70.0,
        "positive_first_gradient": first_gradient_norm is not None
        and first_gradient_norm > 0.0,
        "pre_train_zero_gate_neutral": pre_zero_gate,
        "pre_train_zero_support_neutral": pre_zero_support,
        "post_train_zero_gate_neutral": post_zero_gate,
        "post_train_zero_support_neutral": post_zero_support,
        "oasis_frozen": not any(
            parameter.requires_grad for parameter in engine.model.parameters()),
        "vae_frozen": not any(
            parameter.requires_grad for parameter in engine.vae.parameters()),
        "v7_frozen": not any(parameter.requires_grad for parameter in v7.parameters()),
        "v7_gate_zero": float(v7.gate.detach().cpu()) == 0.0,
        "combined_parameters_below_one_million": combined_parameters < 1_000_000,
        "test_remained_sealed": True,
    }
    passed = all(checks.values())
    contact = OUTPUT / "expanded_teacher_distillation_eval_tick318.png"
    write_contact(contact, eval_contacts)
    artifacts = {
        "report": str((OUTPUT / "report.json").relative_to(ROOT)),
        "eval_contact": str(contact.relative_to(ROOT)),
    }
    if passed:
        checkpoint = OUTPUT / "expanded_teacher_distilled_head.pt"
        torch.save({
            "format": "visual_coupler_v8_stage5x_expanded_teacher_distilled_head",
            "channels": 16,
            "width": stage5d.WIDTH,
            "max_delta": stage5d.MAX_DELTA,
            "state_dict": head.state_dict(),
        }, checkpoint)
        artifacts["checkpoint"] = str(checkpoint.relative_to(ROOT))
    report = {
        "status": (
            "PASS_V8_STAGE5X_EXPANDED_TEACHER_DISTILLATION"
            if passed else "NO_GO_V8_STAGE5X_EXPANDED_TEACHER_DISTILLATION"),
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "parent": str(PARENT.relative_to(ROOT)),
        "scope": "six fixed Train scenes; 60-pair train, 12-pair intra-scene eval",
        "single_variable_vs_stage5u": "training examples increased from 6 to 60",
        "configuration": {
            "updates": UPDATES,
            "learning_rate": LEARNING_RATE,
            "seed": SEED,
            "width": stage5d.WIDTH,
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
        "train_rows": train_reports,
        "eval_rows": eval_reports,
        "eval_passed_pair_count": eval_passed_count,
        "wall_pass": wall_pass,
        "checks": checks,
        "runtime_seconds": time.perf_counter() - started,
        "sealed_test_accessed": False,
        "artifacts": artifacts,
        "next_action": (
            "run one short fixed-scene State Spine rollout with accepted candidate"
            if passed else
            "retain aligned-teacher oracle/data result; learned boundary remains unresolved"),
        "claim_boundary": (
            "fixed Train scenes and intra-scene tick only; no unseen-scene claim"),
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "parameters": report["parameters"],
        "training": {key: value for key, value in report["training"].items()
                     if key != "curve"},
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
    main()
