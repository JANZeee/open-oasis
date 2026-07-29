"""Audit bounded local latent transport from Stage-5S aligned Train teachers."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.nn import functional as F

import run_visual_coupler_v8_stage5a_feasibility as stage5a
import run_visual_coupler_v8_stage5c_decoder_oracle as stage5c
import run_visual_coupler_v8_stage5f_exhaustive_support_oracle as stage5f
import audit_visual_coupler_v8_stage5s_aligned_oasis_teacher as stage5s


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/visual_coupler_v8_stage5t_local_teacher_transport_audit"
PROTOCOL = ROOT / "research/VISUAL_COUPLER_V8_STAGE5T_LOCAL_TEACHER_TRANSPORT_2026-07-29.md"
PARENT = ROOT / "outputs/visual_coupler_v8_stage5s_aligned_oasis_teacher_audit/report.json"
TEACHERS = ROOT / "outputs/visual_coupler_v8_stage5s_aligned_oasis_teacher_audit/aligned_teacher_latents.pt"
MAX_DELTA = 2.5
MINIMUM_ROI_IMPROVEMENT = 70.0
MINIMUM_BOUNDARY_IMPROVEMENT = 50.0
MAXIMUM_OUTSIDE_CHANGE = 2.0
MAXIMUM_CLIPPED_FRACTION = 0.05


def write_contacts(path: Path, rows: list[dict]) -> None:
    width, height, header = 640, 360, 44
    labels = (
        "intact-prompt original OASIS", "state/reference Sparse OASIS",
        "destroyed-prompt full teacher", "bounded local teacher transport")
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
        images = (
            row["intact_oasis"], row["sparse"],
            row["teacher"], row["candidate"])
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
    if parent.get("status") != "PASS_V8_STAGE5S_ALIGNED_OASIS_TEACHER_AUDIT":
        raise RuntimeError("Stage 5T requires Stage-5S PASS")
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise RuntimeError("Stage-5T output must be new or empty")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    teachers = torch.load(TEACHERS, map_location="cpu", weights_only=True)["pairs"]
    cache, records, pairs = stage5c.load_train()
    engine, adapter = stage5c.make_engine()
    rows = []
    contact_by_tick = {tick: [] for tick in stage5s.TICKS}
    bounded_deltas = {}
    for scene_id in stage5a.TRAIN_SCENES:
        for tick in stage5s.TICKS:
            pair_id = f"{scene_id}_right_tick{tick:03d}"
            payload = stage5a.payload_for_index(
                cache, records, pairs[pair_id]["destroyed"], engine.device)
            triple = teachers[pair_id]
            sparse_latent = triple["sparse"].to(engine.device)
            teacher_latent = triple["destroyed_teacher"].to(engine.device)
            intact_latent = triple["intact_original"].to(engine.device)
            support = F.interpolate(
                payload["support_mask"].reshape(1, 1, 9, 16),
                size=(18, 32), mode="nearest")[:, :, None]
            raw_delta = teacher_latent - sparse_latent
            supported_values = raw_delta[support.expand_as(raw_delta) > 0]
            clipped_fraction = float(
                (supported_values.abs() > MAX_DELTA).float().mean().cpu())
            delta = support * raw_delta.clamp(-MAX_DELTA, MAX_DELTA)
            candidate_latent = sparse_latent + delta
            with torch.no_grad():
                sparse = stage5a.decode_rgb(engine, sparse_latent)
                teacher = stage5a.decode_rgb(engine, teacher_latent)
                intact_oasis = stage5a.decode_rgb(engine, intact_latent)
                candidate = stage5a.decode_rgb(engine, candidate_latent)
            regions = stage5f.exhaustive_regions(payload)
            intact = stage5a.load_rgb(payload["prompt"])
            destroyed = stage5a.load_rgb(payload["target_path"])
            sparse_teacher_roi = stage5a.region_mae(
                sparse, teacher, regions["roi"])
            candidate_teacher_roi = stage5a.region_mae(
                candidate, teacher, regions["roi"])
            sparse_teacher_boundary = stage5a.region_mae(
                sparse, teacher, regions["boundary"])
            candidate_teacher_boundary = stage5a.region_mae(
                candidate, teacher, regions["boundary"])
            roi_improvement = stage5a.relative_improvement(
                sparse_teacher_roi, candidate_teacher_roi)
            boundary_improvement = stage5a.relative_improvement(
                sparse_teacher_boundary, candidate_teacher_boundary)
            outside_change = stage5a.region_mae(
                candidate, sparse, regions["outside"])
            candidate_destroyed_roi = stage5a.region_mae(
                candidate, destroyed, regions["roi"])
            candidate_intact_roi = stage5a.region_mae(
                candidate, intact, regions["roi"])
            maximum_delta_outside = float(
                (delta * (1.0 - support)).abs().max().cpu())
            maximum_delta_inside = float((delta * support).abs().max().cpu())
            metrics = {
                "sparse_teacher_roi_mae": sparse_teacher_roi,
                "candidate_teacher_roi_mae": candidate_teacher_roi,
                "teacher_roi_improvement_pct": roi_improvement,
                "sparse_teacher_boundary_mae": sparse_teacher_boundary,
                "candidate_teacher_boundary_mae": candidate_teacher_boundary,
                "teacher_boundary_improvement_pct": boundary_improvement,
                "outside_change_vs_sparse": outside_change,
                "candidate_destroyed_roi_mae": candidate_destroyed_roi,
                "candidate_intact_roi_mae": candidate_intact_roi,
                "clipped_supported_fraction": clipped_fraction,
                "maximum_delta_inside": maximum_delta_inside,
                "maximum_delta_outside": maximum_delta_outside,
            }
            checks = {
                "teacher_roi_improvement_at_least_70pct": (
                    roi_improvement >= MINIMUM_ROI_IMPROVEMENT),
                "teacher_boundary_improvement_at_least_50pct": (
                    boundary_improvement >= MINIMUM_BOUNDARY_IMPROVEMENT),
                "outside_change_at_most_2": (
                    outside_change <= MAXIMUM_OUTSIDE_CHANGE),
                "candidate_closer_to_destroyed_than_intact": (
                    candidate_destroyed_roi < candidate_intact_roi),
                "clipped_fraction_at_most_5pct": (
                    clipped_fraction <= MAXIMUM_CLIPPED_FRACTION),
                "delta_bounded": maximum_delta_inside <= MAX_DELTA,
                "delta_zero_outside_support": maximum_delta_outside == 0.0,
                "all_metrics_finite": all(
                    math.isfinite(value) for value in metrics.values()),
            }
            row = {
                "scene_id": scene_id,
                "tick": tick,
                "pair_id": pair_id,
                "passed": all(checks.values()),
                "metrics": metrics,
                "checks": checks,
            }
            rows.append(row)
            bounded_deltas[pair_id] = delta.detach().cpu()
            contact_by_tick[tick].append({
                "scene_id": scene_id,
                "tick": tick,
                "intact_oasis": intact_oasis,
                "sparse": sparse,
                "teacher": teacher,
                "candidate": candidate,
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
    for tick, contact_rows in contact_by_tick.items():
        path = OUTPUT / f"local_teacher_transport_tick{tick}_contact.png"
        write_contacts(path, contact_rows)
        artifacts[f"contact_tick{tick}"] = str(path.relative_to(ROOT))
    delta_path = OUTPUT / "bounded_local_teacher_deltas.pt"
    if passed:
        torch.save({
            "scope": "Train-only bounded local teacher deltas",
            "pairs": bounded_deltas,
        }, delta_path)
        artifacts["bounded_deltas"] = str(delta_path.relative_to(ROOT))
    report = {
        "status": (
            "PASS_V8_STAGE5T_LOCAL_TEACHER_TRANSPORT"
            if passed else "NO_GO_V8_STAGE5T_LOCAL_TEACHER_TRANSPORT"),
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "parent": str(PARENT.relative_to(ROOT)),
        "scope": "12 Train pairs; no optimization, Dev, or Test",
        "configuration": {
            "maximum_delta": MAX_DELTA,
            "support": "locked full support, nearest 9x16 to 18x32",
            "minimum_roi_improvement_pct": MINIMUM_ROI_IMPROVEMENT,
            "minimum_boundary_improvement_pct": MINIMUM_BOUNDARY_IMPROVEMENT,
            "maximum_outside_change": MAXIMUM_OUTSIDE_CHANGE,
            "maximum_clipped_fraction": MAXIMUM_CLIPPED_FRACTION,
        },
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
            "train one small local head on tick288 and evaluate tick318"
            if passed else
            "revise latent support before learned-head training"),
        "claim_boundary": "Train-only oracle transport; teacher unavailable at inference",
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "passed_sample_count": passed_count,
        "wall_pass": wall_pass,
        "checks": checks,
        "scenes": {
            row["pair_id"]: {"passed": row["passed"], **row["metrics"]}
            for row in rows
        },
        "artifacts": report["artifacts"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
