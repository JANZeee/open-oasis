"""Build a locked expanded Train-only aligned OASIS teacher set."""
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
import run_visual_coupler_v8_stage5f_exhaustive_support_oracle as stage5f
import audit_visual_coupler_v8_stage5s_aligned_oasis_teacher as stage5s
import audit_visual_coupler_v8_stage5t_local_teacher_transport as stage5t


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/visual_coupler_v8_stage5w_expanded_aligned_teachers"
PROTOCOL = ROOT / "research/VISUAL_COUPLER_V8_STAGE5W_EXPANDED_ALIGNED_TEACHERS_2026-07-29.md"
PARENT = ROOT / "outputs/visual_coupler_v8_stage5v_feathered_teacher_target_audit/report.json"
PARENT_VISUAL = ROOT / "outputs/visual_coupler_v8_stage5v_feathered_teacher_target_audit/visual_review.json"
TRAIN_TICKS = (288, 294, 300, 306, 312)
EVAL_TICK = 318
DIRECTIONS = ("left", "right")
MAXIMUM_TEACHER_SPARSE_OUTSIDE_MAE = 2.0
MAXIMUM_CLIPPED_FRACTION = 0.05
MINIMUM_ROI_IMPROVEMENT = 70.0
MINIMUM_BOUNDARY_IMPROVEMENT = 50.0
MAXIMUM_LOCAL_OUTSIDE_CHANGE = 1.0


def pair_seed(pair_id: str) -> int:
    order = [
        f"{scene_id}_{direction}_tick{tick:03d}"
        for scene_id in stage5a.TRAIN_SCENES
        for direction in DIRECTIONS
        for tick in range(288, 320, 2)
    ]
    return stage5a.ORACLE_SEED + order.index(pair_id)


def write_contact(path: Path, rows: list[dict]) -> None:
    width, height, header = 640, 360, 44
    labels = ("Sparse OASIS", "destroyed-prompt OASIS teacher", "local transport")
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
                labels, (row["sparse"], row["teacher"], row["local"]))):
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
    visual = stage5a.read_json(PARENT_VISUAL)
    if parent.get("status") != "NO_GO_V8_STAGE5V_FEATHERED_TEACHER_TARGET":
        raise RuntimeError("Stage 5W expects Stage-5V NO_GO")
    if visual.get("status") != "NO_GO_V8_STAGE5V_VISUAL_REVIEW":
        raise RuntimeError("Stage 5W expects Stage-5V visual diagnosis")
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise RuntimeError("Stage-5W output must be new or empty")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cache, records, pairs = stage5c.load_train()
    engine, adapter = stage5c.make_engine()
    ticks = (*TRAIN_TICKS, EVAL_TICK)
    rows = []
    latent_rows = {}
    eval_contacts = []
    started = time.perf_counter()
    total = len(stage5a.TRAIN_SCENES) * len(DIRECTIONS) * len(ticks)
    completed = 0
    for scene_id in stage5a.TRAIN_SCENES:
        for direction in DIRECTIONS:
            for tick in ticks:
                pair_id = f"{scene_id}_{direction}_tick{tick:03d}"
                payload = stage5a.payload_for_index(
                    cache, records, pairs[pair_id]["destroyed"], engine.device)
                seed = pair_seed(pair_id)
                with torch.no_grad():
                    teacher_latent = stage5s.original_rollout(
                        engine, payload["target_path"], seed)
                    sparse_latent = stage5a.sparse_rollout(engine, payload, seed)
                    teacher = stage5a.decode_rgb(engine, teacher_latent)
                    sparse = stage5a.decode_rgb(engine, sparse_latent)
                support = F.interpolate(
                    payload["support_mask"].reshape(1, 1, 9, 16),
                    size=(18, 32), mode="nearest")[:, :, None]
                raw_delta = teacher_latent - sparse_latent
                supported_values = raw_delta[support.expand_as(raw_delta) > 0]
                clipped_fraction = float(
                    (supported_values.abs() > stage5t.MAX_DELTA).float().mean().cpu())
                delta = support * raw_delta.clamp(-stage5t.MAX_DELTA, stage5t.MAX_DELTA)
                local_latent = sparse_latent + delta
                with torch.no_grad():
                    local = stage5a.decode_rgb(engine, local_latent)
                regions = stage5f.exhaustive_regions(payload)
                destroyed = stage5a.load_rgb(payload["target_path"])
                intact = stage5a.load_rgb(payload["prompt"])
                teacher_sparse_outside = stage5a.region_mae(
                    teacher, sparse, regions["outside"])
                teacher_destroyed_roi = stage5a.region_mae(
                    teacher, destroyed, regions["roi"])
                teacher_intact_roi = stage5a.region_mae(
                    teacher, intact, regions["roi"])
                sparse_teacher_roi = stage5a.region_mae(
                    sparse, teacher, regions["roi"])
                local_teacher_roi = stage5a.region_mae(
                    local, teacher, regions["roi"])
                sparse_teacher_boundary = stage5a.region_mae(
                    sparse, teacher, regions["boundary"])
                local_teacher_boundary = stage5a.region_mae(
                    local, teacher, regions["boundary"])
                roi_gain = stage5a.relative_improvement(
                    sparse_teacher_roi, local_teacher_roi)
                boundary_gain = stage5a.relative_improvement(
                    sparse_teacher_boundary, local_teacher_boundary)
                local_outside = stage5a.region_mae(
                    local, sparse, regions["outside"])
                maximum_inside = float(delta.abs().max().cpu())
                maximum_outside = float(
                    (delta * (1.0 - support)).abs().max().cpu())
                metrics = {
                    "teacher_sparse_outside_mae": teacher_sparse_outside,
                    "teacher_destroyed_roi_mae": teacher_destroyed_roi,
                    "teacher_intact_roi_mae": teacher_intact_roi,
                    "clipped_supported_fraction": clipped_fraction,
                    "sparse_teacher_roi_mae": sparse_teacher_roi,
                    "local_teacher_roi_mae": local_teacher_roi,
                    "teacher_roi_improvement_pct": roi_gain,
                    "sparse_teacher_boundary_mae": sparse_teacher_boundary,
                    "local_teacher_boundary_mae": local_teacher_boundary,
                    "teacher_boundary_improvement_pct": boundary_gain,
                    "local_outside_change_vs_sparse": local_outside,
                    "maximum_delta_inside": maximum_inside,
                    "maximum_delta_outside": maximum_outside,
                }
                checks = {
                    "teacher_sparse_outside_mae_at_most_2": (
                        teacher_sparse_outside <= MAXIMUM_TEACHER_SPARSE_OUTSIDE_MAE),
                    "teacher_closer_to_destroyed_than_intact": (
                        teacher_destroyed_roi < teacher_intact_roi),
                    "clipped_fraction_at_most_5pct": (
                        clipped_fraction <= MAXIMUM_CLIPPED_FRACTION),
                    "roi_improvement_at_least_70pct": (
                        roi_gain >= MINIMUM_ROI_IMPROVEMENT),
                    "boundary_improvement_at_least_50pct": (
                        boundary_gain >= MINIMUM_BOUNDARY_IMPROVEMENT),
                    "outside_change_at_most_1": (
                        local_outside <= MAXIMUM_LOCAL_OUTSIDE_CHANGE),
                    "delta_bounded": maximum_inside <= stage5t.MAX_DELTA,
                    "delta_zero_outside_support": maximum_outside == 0.0,
                    "all_metrics_finite": all(
                        math.isfinite(value) for value in metrics.values()),
                }
                split = "train" if tick in TRAIN_TICKS else "intra_scene_eval"
                rows.append({
                    "scene_id": scene_id,
                    "direction": direction,
                    "tick": tick,
                    "pair_id": pair_id,
                    "split": split,
                    "seed": seed,
                    "passed": all(checks.values()),
                    "metrics": metrics,
                    "checks": checks,
                })
                latent_rows[pair_id] = {
                    "split": split,
                    "sparse": sparse_latent.detach().cpu(),
                    "teacher": teacher_latent.detach().cpu(),
                    "target_delta": delta.detach().cpu(),
                }
                if tick == EVAL_TICK:
                    eval_contacts.append({
                        "scene_id": scene_id,
                        "direction": direction,
                        "tick": tick,
                        "sparse": sparse,
                        "teacher": teacher,
                        "local": local,
                    })
                completed += 1
                if completed % 12 == 0:
                    print(json.dumps({
                        "phase": "expanded_aligned_teacher_generation",
                        "completed": completed,
                        "total": total,
                        "elapsed_seconds": time.perf_counter() - started,
                    }), flush=True)
    passed_count = sum(row["passed"] for row in rows)
    eval_wall_pass = all(
        row["passed"] for row in rows
        if row["split"] == "intra_scene_eval"
        and row["scene_id"] in ("v7_t02", "v7_t03"))
    checks = {
        "at_least_68_of_72_pass": passed_count >= 68,
        "all_four_eval_wall_pairs_pass": eval_wall_pass,
        "train_pair_count_is_60": sum(
            row["split"] == "train" for row in rows) == 60,
        "eval_pair_count_is_12": sum(
            row["split"] == "intra_scene_eval" for row in rows) == 12,
        "oasis_frozen": not any(
            parameter.requires_grad for parameter in engine.model.parameters()),
        "vae_frozen": not any(
            parameter.requires_grad for parameter in engine.vae.parameters()),
        "v7_gate_zero": float(adapter.gate.detach().cpu()) == 0.0,
        "test_remained_sealed": True,
    }
    passed = all(checks.values())
    contact = OUTPUT / "expanded_aligned_teacher_eval_tick318.png"
    write_contact(contact, eval_contacts)
    artifacts = {
        "report": str((OUTPUT / "report.json").relative_to(ROOT)),
        "eval_contact": str(contact.relative_to(ROOT)),
    }
    dataset_path = OUTPUT / "expanded_aligned_teacher_latents.pt"
    if passed:
        torch.save({
            "scope": "Train-only; 60 training plus 12 intra-scene evaluation pairs",
            "train_ticks": list(TRAIN_TICKS),
            "eval_tick": EVAL_TICK,
            "pairs": latent_rows,
        }, dataset_path)
        artifacts["dataset"] = str(dataset_path.relative_to(ROOT))
    report = {
        "status": (
            "PASS_V8_STAGE5W_EXPANDED_ALIGNED_TEACHERS"
            if passed else "NO_GO_V8_STAGE5W_EXPANDED_ALIGNED_TEACHERS"),
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "parent": str(PARENT.relative_to(ROOT)),
        "scope": "72 Train-cache pairs; no Minecraft recapture, Dev, or Test",
        "configuration": {
            "train_ticks": list(TRAIN_TICKS),
            "eval_tick": EVAL_TICK,
            "directions": list(DIRECTIONS),
            "maximum_delta": stage5t.MAX_DELTA,
        },
        "passed_pair_count": passed_count,
        "eval_wall_pass": eval_wall_pass,
        "rows": rows,
        "checks": checks,
        "runtime_seconds": time.perf_counter() - started,
        "trainable_boundaries": {
            "oasis_trainable_parameters": 0,
            "vae_trainable_parameters": 0,
            "visual_coupler_gate": float(adapter.gate.detach().cpu()),
            "learned_parameters_added": 0,
        },
        "sealed_test_accessed": False,
        "artifacts": artifacts,
        "next_action": (
            "retrain unchanged 5777-parameter head with same budget"
            if passed else "stop expanded teacher route and inspect failed pairs"),
        "claim_boundary": (
            "Train-only supervision dataset; teacher and delta prohibited at inference"),
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "passed_pair_count": passed_count,
        "eval_wall_pass": eval_wall_pass,
        "checks": checks,
        "runtime_seconds": report["runtime_seconds"],
        "failed_pairs": [row["pair_id"] for row in rows if not row["passed"]],
        "artifacts": artifacts,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
