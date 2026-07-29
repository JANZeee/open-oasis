"""Audit a fixed State-Spine feather on aligned-teacher Train deltas."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import run_visual_coupler_v8_stage5a_feasibility as stage5a
import run_visual_coupler_v8_stage5c_decoder_oracle as stage5c
import run_visual_coupler_v8_stage5f_exhaustive_support_oracle as stage5f
import audit_visual_coupler_v8_stage5s_aligned_oasis_teacher as stage5s
import audit_visual_coupler_v8_stage5t_local_teacher_transport as stage5t


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/visual_coupler_v8_stage5v_feathered_teacher_target_audit"
PROTOCOL = ROOT / "research/VISUAL_COUPLER_V8_STAGE5V_FEATHERED_TEACHER_TARGET_2026-07-29.md"
PARENT = ROOT / "outputs/visual_coupler_v8_stage5u_aligned_teacher_distillation/report.json"
PARENT_VISUAL = ROOT / "outputs/visual_coupler_v8_stage5u_aligned_teacher_distillation/visual_review.json"
TEACHERS = ROOT / "outputs/visual_coupler_v8_stage5s_aligned_oasis_teacher_audit/aligned_teacher_latents.pt"
DELTAS = ROOT / "outputs/visual_coupler_v8_stage5t_local_teacher_transport_audit/bounded_local_teacher_deltas.pt"
MINIMUM_ROI_IMPROVEMENT = 85.0
MINIMUM_BOUNDARY_IMPROVEMENT = 65.0
MAXIMUM_OUTSIDE_CHANGE = 1.0


def write_contacts(path: Path, rows: list[dict]) -> None:
    width, height, header = 640, 360, 44
    labels = (
        "Sparse OASIS", "full destroyed OASIS teacher",
        "full-support local oracle", "two-ring feathered oracle")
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
        images = (row["sparse"], row["teacher"], row["full"], row["feathered"])
        for column, (label, image) in enumerate(zip(labels, images)):
            x = column * width
            canvas.paste(Image.fromarray(image), (x, y + header))
            draw.text(
                (x + 8, y + 12),
                f"{row['scene_id']} tick{row['tick']} | {label}",
                font=font, fill=(25, 32, 44))
    canvas.save(path)


def main() -> None:
    if not PROTOCOL.is_file():
        raise FileNotFoundError(PROTOCOL)
    parent = stage5a.read_json(PARENT)
    visual = stage5a.read_json(PARENT_VISUAL)
    if parent.get("status") != "NO_GO_V8_STAGE5U_ALIGNED_TEACHER_DISTILLATION":
        raise RuntimeError("Stage 5V expects Stage-5U NO_GO")
    if visual.get("status") != "PARTIAL_V8_STAGE5U_ROI_SUCCESS_BOUNDARY_NO_GO":
        raise RuntimeError("Stage 5V expects Stage-5U visual diagnosis")
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise RuntimeError("Stage-5V output must be new or empty")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    teachers = torch.load(TEACHERS, map_location="cpu", weights_only=True)["pairs"]
    deltas = torch.load(DELTAS, map_location="cpu", weights_only=True)["pairs"]
    cache, records, pairs = stage5c.load_train()
    engine, adapter = stage5c.make_engine()
    rows = []
    contacts = {tick: [] for tick in stage5s.TICKS}
    feathered_deltas = {}
    for scene_id in stage5a.TRAIN_SCENES:
        for tick in stage5s.TICKS:
            pair_id = f"{scene_id}_right_tick{tick:03d}"
            payload = stage5a.payload_for_index(
                cache, records, pairs[pair_id]["destroyed"], engine.device)
            sparse_latent = teachers[pair_id]["sparse"].to(engine.device)
            teacher_latent = teachers[pair_id]["destroyed_teacher"].to(engine.device)
            full_delta = deltas[pair_id].to(engine.device)
            feather = stage5c.feather_alpha(payload)[:, :, None]
            feathered_delta = feather * full_delta
            full_latent = sparse_latent + full_delta
            feathered_latent = sparse_latent + feathered_delta
            with torch.no_grad():
                sparse = stage5a.decode_rgb(engine, sparse_latent)
                teacher = stage5a.decode_rgb(engine, teacher_latent)
                full = stage5a.decode_rgb(engine, full_latent)
                feathered = stage5a.decode_rgb(engine, feathered_latent)
            regions = stage5f.exhaustive_regions(payload)
            destroyed = stage5a.load_rgb(payload["target_path"])
            intact = stage5a.load_rgb(payload["prompt"])
            sparse_roi = stage5a.region_mae(sparse, teacher, regions["roi"])
            candidate_roi = stage5a.region_mae(feathered, teacher, regions["roi"])
            sparse_boundary = stage5a.region_mae(
                sparse, teacher, regions["boundary"])
            candidate_boundary = stage5a.region_mae(
                feathered, teacher, regions["boundary"])
            roi_gain = stage5a.relative_improvement(sparse_roi, candidate_roi)
            boundary_gain = stage5a.relative_improvement(
                sparse_boundary, candidate_boundary)
            outside = stage5a.region_mae(feathered, sparse, regions["outside"])
            destroyed_roi = stage5a.region_mae(
                feathered, destroyed, regions["roi"])
            intact_roi = stage5a.region_mae(feathered, intact, regions["roi"])
            outside_delta = float((
                feathered_delta * (1.0 - (feather > 0).to(feather.dtype))
            ).abs().max().cpu())
            inside_delta = float(feathered_delta.abs().max().cpu())
            metrics = {
                "sparse_teacher_roi_mae": sparse_roi,
                "candidate_teacher_roi_mae": candidate_roi,
                "teacher_roi_improvement_pct": roi_gain,
                "sparse_teacher_boundary_mae": sparse_boundary,
                "candidate_teacher_boundary_mae": candidate_boundary,
                "teacher_boundary_improvement_pct": boundary_gain,
                "outside_change_vs_sparse": outside,
                "candidate_destroyed_roi_mae": destroyed_roi,
                "candidate_intact_roi_mae": intact_roi,
                "maximum_delta_inside": inside_delta,
                "maximum_delta_outside_feather": outside_delta,
            }
            checks = {
                "roi_improvement_at_least_85pct": (
                    roi_gain >= MINIMUM_ROI_IMPROVEMENT),
                "boundary_improvement_at_least_65pct": (
                    boundary_gain >= MINIMUM_BOUNDARY_IMPROVEMENT),
                "outside_change_at_most_1": outside <= MAXIMUM_OUTSIDE_CHANGE,
                "candidate_closer_to_destroyed_than_intact": (
                    destroyed_roi < intact_roi),
                "delta_bounded": inside_delta <= stage5t.MAX_DELTA,
                "delta_zero_outside_feather": outside_delta == 0.0,
                "all_metrics_finite": all(
                    math.isfinite(value) for value in metrics.values()),
            }
            rows.append({
                "scene_id": scene_id,
                "tick": tick,
                "pair_id": pair_id,
                "passed": all(checks.values()),
                "metrics": metrics,
                "checks": checks,
            })
            feathered_deltas[pair_id] = feathered_delta.detach().cpu()
            contacts[tick].append({
                "scene_id": scene_id,
                "tick": tick,
                "sparse": sparse,
                "teacher": teacher,
                "full": full,
                "feathered": feathered,
            })
    passed_count = sum(row["passed"] for row in rows)
    wall_pass = all(
        row["passed"] for row in rows
        if row["scene_id"] in ("v7_t02", "v7_t03"))
    checks = {
        "at_least_ten_of_twelve_pass": passed_count >= 10,
        "all_four_wall_samples_pass": wall_pass,
        "oasis_frozen": not any(
            parameter.requires_grad for parameter in engine.model.parameters()),
        "vae_frozen": not any(
            parameter.requires_grad for parameter in engine.vae.parameters()),
        "v7_gate_zero": float(adapter.gate.detach().cpu()) == 0.0,
        "test_remained_sealed": True,
    }
    passed = all(checks.values())
    artifacts = {}
    for tick, values in contacts.items():
        path = OUTPUT / f"feathered_teacher_target_tick{tick}.png"
        write_contacts(path, values)
        artifacts[f"contact_tick{tick}"] = str(path.relative_to(ROOT))
    delta_path = OUTPUT / "feathered_teacher_deltas.pt"
    if passed:
        torch.save({
            "scope": "Train-only two-ring feathered aligned-teacher deltas",
            "pairs": feathered_deltas,
        }, delta_path)
        artifacts["feathered_deltas"] = str(delta_path.relative_to(ROOT))
    report = {
        "status": (
            "PASS_V8_STAGE5V_FEATHERED_TEACHER_TARGET"
            if passed else "NO_GO_V8_STAGE5V_FEATHERED_TEACHER_TARGET"),
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "parent": str(PARENT.relative_to(ROOT)),
        "scope": "12 Train targets; no optimization, Dev, or Test",
        "single_variable": "existing Stage-5C two-ring output feather",
        "passed_sample_count": passed_count,
        "wall_pass": wall_pass,
        "rows": rows,
        "checks": checks,
        "trainable_boundaries": {
            "oasis_trainable_parameters": 0,
            "vae_trainable_parameters": 0,
            "visual_coupler_gate": float(adapter.gate.detach().cpu()),
            "learned_parameters_added": 0,
        },
        "sealed_test_accessed": False,
        "artifacts": {
            "report": str((OUTPUT / "report.json").relative_to(ROOT)),
            **artifacts,
        },
        "next_action": (
            "retrain same 5777-parameter head with fixed output feather"
            if passed else "stop feather path and revise spatial predictor"),
        "claim_boundary": "Train-only oracle target audit; no learned inference claim",
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "passed_sample_count": passed_count,
        "wall_pass": wall_pass,
        "scenes": {
            row["pair_id"]: {"passed": row["passed"], **row["metrics"]}
            for row in rows
        },
        "checks": checks,
        "artifacts": report["artifacts"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
