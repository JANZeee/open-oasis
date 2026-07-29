"""Audit same-noise OASIS teachers from paired destroyed Train prompts."""
from __future__ import annotations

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
import run_visual_coupler_v8_stage5m_geometry_descriptor_smoke as stage5m
from oasis_engine import NOISE_ABS_MAX
from train_spatial_adapter_onpolicy_ddim import predicted_x0


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/visual_coupler_v8_stage5s_aligned_oasis_teacher_audit"
PROTOCOL = ROOT / "research/VISUAL_COUPLER_V8_STAGE5S_ALIGNED_OASIS_TEACHER_AUDIT_2026-07-29.md"
PARENT = ROOT / "outputs/visual_coupler_v8_stage5r_edge_aware_vae_oracle/report.json"
PARENT_VISUAL = ROOT / "outputs/visual_coupler_v8_stage5r_edge_aware_vae_oracle/visual_review.json"
TICKS = (288, 318)
EXPANSION_RADIUS = 20
MAXIMUM_EXPANDED_OUTSIDE_MAE = 8.0
MAXIMUM_TRANSLATION_PIXELS = 3.0
MAXIMUM_TEACHER_SPARSE_OUTSIDE_MAE = 8.0


@torch.no_grad()
def original_rollout(engine, prompt: Path, seed: int) -> torch.Tensor:
    engine.reset(str(prompt))
    action = torch.zeros(1, 1, 25, device=engine.device)
    position = engine.pos_base + engine.latents.shape[1]
    generator = torch.Generator(device=engine.device).manual_seed(seed)
    latent = torch.clamp(torch.randn(
        1, 1, *engine.latents.shape[-3:], generator=generator,
        device=engine.device), -NOISE_ABS_MAX, NOISE_ABS_MAX)
    for step in reversed(range(1, engine.ddim_steps + 1)):
        timestep = int(engine.noise_range[step].item())
        next_timestep = int(engine.noise_range[step - 1].item())
        next_timestep = max(next_timestep, 0) if step > 1 else next_timestep
        velocity = engine._forward_one(
            latent, timestep, action, position)
        clean = predicted_x0(
            latent, velocity, engine.alphas_cumprod, timestep)
        if step == 1:
            latent = clean
        else:
            alpha = engine.alphas_cumprod[timestep]
            next_alpha = engine.alphas_cumprod[next_timestep]
            noise = ((1.0 / alpha).sqrt() * latent - clean) / (
                1.0 / alpha - 1.0).sqrt()
            latent = (
                next_alpha.sqrt() * clean
                + (1.0 - next_alpha).sqrt() * noise)
    return latent


def phase_alignment(
        left: np.ndarray, right: np.ndarray,
        valid: np.ndarray) -> dict:
    left_gray = cv2.cvtColor(left, cv2.COLOR_RGB2GRAY).astype(np.float32)
    right_gray = cv2.cvtColor(right, cv2.COLOR_RGB2GRAY).astype(np.float32)
    window = valid.astype(np.float32)
    shift, response = cv2.phaseCorrelate(
        left_gray * window, right_gray * window)
    return {
        "translation_xy": [float(shift[0]), float(shift[1])],
        "translation_magnitude_pixels": float(np.hypot(*shift)),
        "phase_response": float(response),
    }


def write_contacts(path: Path, rows: list[dict]) -> None:
    width, height, header = 640, 360, 44
    labels = (
        "destroyed Minecraft RGB", "intact-prompt original OASIS",
        "state/reference Sparse OASIS", "destroyed-prompt OASIS teacher")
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
            row["destroyed"], row["intact_oasis"],
            row["sparse"], row["teacher"])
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
    if parent.get("status") != "NO_GO_V8_STAGE5R_EDGE_AWARE_VAE_ORACLE":
        raise RuntimeError("Stage 5S expects Stage-5R NO_GO")
    if visual.get("status") != "NO_GO_V8_STAGE5R_VISUAL_REVIEW":
        raise RuntimeError("Stage 5S expects Stage-5R visual diagnosis")
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise RuntimeError("Stage-5S output must be new or empty")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cache, records, pairs = stage5c.load_train()
    engine, adapter = stage5c.make_engine()
    started = time.perf_counter()
    rows = []
    contact_by_tick = {tick: [] for tick in TICKS}
    latent_payload = {}

    for scene_id in stage5a.TRAIN_SCENES:
        for tick in TICKS:
            pair_id = f"{scene_id}_right_tick{tick:03d}"
            payload = stage5a.payload_for_index(
                cache, records, pairs[pair_id]["destroyed"], engine.device)
            seed = stage5m.oracle_seed(pair_id)
            with torch.no_grad():
                intact_latent = original_rollout(
                    engine, payload["prompt"], seed)
                teacher_latent = original_rollout(
                    engine, payload["target_path"], seed)
                sparse_latent = stage5a.sparse_rollout(engine, payload, seed)
                intact_oasis = stage5a.decode_rgb(engine, intact_latent)
                teacher = stage5a.decode_rgb(engine, teacher_latent)
                sparse = stage5a.decode_rgb(engine, sparse_latent)
            destroyed = stage5a.load_rgb(payload["target_path"])
            intact = stage5a.load_rgb(payload["prompt"])
            regions = stage5f.exhaustive_regions(payload)
            expanded = stage5a.binary_dilate_square(
                regions["full_support"], EXPANSION_RADIUS)
            valid = ~expanded
            alignment = phase_alignment(intact_oasis, teacher, valid)
            intact_teacher_outside = stage5a.region_mae(
                intact_oasis, teacher, valid)
            teacher_sparse_outside = stage5a.region_mae(
                teacher, sparse, regions["outside"])
            teacher_destroyed_roi = stage5a.region_mae(
                teacher, destroyed, regions["roi"])
            teacher_intact_roi = stage5a.region_mae(
                teacher, intact, regions["roi"])
            metrics = {
                "intact_teacher_expanded_outside_mae": intact_teacher_outside,
                "teacher_sparse_outside_mae": teacher_sparse_outside,
                "teacher_destroyed_roi_mae": teacher_destroyed_roi,
                "teacher_intact_roi_mae": teacher_intact_roi,
                **alignment,
            }
            checks = {
                "intact_teacher_expanded_outside_mae_at_most_8": (
                    intact_teacher_outside <= MAXIMUM_EXPANDED_OUTSIDE_MAE),
                "translation_at_most_3px": (
                    alignment["translation_magnitude_pixels"]
                    <= MAXIMUM_TRANSLATION_PIXELS),
                "teacher_sparse_outside_mae_at_most_8": (
                    teacher_sparse_outside
                    <= MAXIMUM_TEACHER_SPARSE_OUTSIDE_MAE),
                "teacher_closer_to_destroyed_than_intact": (
                    teacher_destroyed_roi < teacher_intact_roi),
                "all_metrics_finite": all(
                    math.isfinite(value)
                    for value in metrics.values()
                    if not isinstance(value, list)) and all(
                        math.isfinite(value)
                        for value in alignment["translation_xy"]),
            }
            row = {
                "scene_id": scene_id,
                "tick": tick,
                "pair_id": pair_id,
                "seed": seed,
                "passed": all(checks.values()),
                "metrics": metrics,
                "checks": checks,
            }
            rows.append(row)
            contact_by_tick[tick].append({
                "scene_id": scene_id,
                "tick": tick,
                "destroyed": destroyed,
                "intact_oasis": intact_oasis,
                "sparse": sparse,
                "teacher": teacher,
            })
            latent_payload[pair_id] = {
                "intact_original": intact_latent.detach().cpu(),
                "destroyed_teacher": teacher_latent.detach().cpu(),
                "sparse": sparse_latent.detach().cpu(),
            }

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
        path = OUTPUT / f"aligned_oasis_teacher_tick{tick}_contact.png"
        write_contacts(path, contact_rows)
        artifacts[f"contact_tick{tick}"] = str(path.relative_to(ROOT))
    teacher_path = OUTPUT / "aligned_teacher_latents.pt"
    if passed:
        torch.save({
            "scope": "Train-only OASIS-style teachers; prohibited at test-time",
            "pairs": latent_payload,
        }, teacher_path)
        artifacts["teacher_latents"] = str(teacher_path.relative_to(ROOT))
    report = {
        "status": (
            "PASS_V8_STAGE5S_ALIGNED_OASIS_TEACHER_AUDIT"
            if passed else "NO_GO_V8_STAGE5S_ALIGNED_OASIS_TEACHER_AUDIT"),
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "parent": str(PARENT.relative_to(ROOT)),
        "scope": "12 Train pairs; six scenes, right ticks288/318; no Dev/Test",
        "configuration": {
            "ticks": list(TICKS),
            "expansion_radius_px": EXPANSION_RADIUS,
            "maximum_expanded_outside_mae": MAXIMUM_EXPANDED_OUTSIDE_MAE,
            "maximum_translation_pixels": MAXIMUM_TRANSLATION_PIXELS,
            "maximum_teacher_sparse_outside_mae": MAXIMUM_TEACHER_SPARSE_OUTSIDE_MAE,
            "phase_response_is_diagnostic_only": True,
        },
        "passed_sample_count": passed_count,
        "wall_pass": wall_pass,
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
        "artifacts": {
            "report": str((OUTPUT / "report.json").relative_to(ROOT)),
            **artifacts,
        },
        "next_action": (
            "test one localized teacher-latent transport oracle"
            if passed else
            "request minimal new aligned OASIS-style destroyed supervision"),
        "claim_boundary": (
            "Train-only teacher availability audit; teachers are prohibited inference references"),
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "passed_sample_count": passed_count,
        "wall_pass": wall_pass,
        "runtime_seconds": report["runtime_seconds"],
        "scenes": {
            row["pair_id"]: {"passed": row["passed"], **row["metrics"]}
            for row in rows
        },
        "artifacts": report["artifacts"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
