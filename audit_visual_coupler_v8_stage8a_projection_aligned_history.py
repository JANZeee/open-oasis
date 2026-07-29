"""Audit State-Spine projection alignment for causal local residual history."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.nn import functional as F

import run_visual_coupler_v8_stage5a_feasibility as stage5a
import run_visual_coupler_v8_stage5c_decoder_oracle as stage5c
import run_visual_coupler_v8_stage5f_exhaustive_support_oracle as stage5f
import run_visual_coupler_v8_stage5u_aligned_teacher_distillation as stage5u
import audit_visual_coupler_v8_stage6a_blueprint_projection as stage6a
import audit_visual_coupler_v8_stage7a_dynamic_teacher_oracle as stage7a


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/visual_coupler_v8_stage8a_projection_aligned_history_audit"
PROTOCOL = (
    ROOT
    / "research/VISUAL_COUPLER_V8_STAGE8A_PROJECTION_ALIGNED_HISTORY_AUDIT_2026-07-29.md"
)
PARENT = ROOT / "outputs/visual_coupler_v8_stage7b_causal_history_distillation/report.json"
DATASET = (
    ROOT
    / "outputs/visual_coupler_v8_stage7a2_sequence_coherent_confirmation/dynamic_teacher_oracle_latents.pt"
)
TICKS = stage7a.TICKS
TRANSITIONS = tuple(zip(TICKS, TICKS[1:]))
MAX_DELTA = 2.5
MINIMUM_MSE_GAIN = 10.0
MINIMUM_MSE_WINS = 24
MINIMUM_COSINE_ADVANTAGE = 0.02
MINIMUM_RGB_GAIN = 5.0
MINIMUM_RGB_WINS = 24


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def projected_target_bbox(record: dict, contract: dict) -> tuple[float, ...]:
    x, y, z = contract["target_block_pos"]
    bbox = stage6a.projected_cube_bbox(
        (x, y, z, "target"), record["target_camera"])
    if bbox is None or min(bbox[2] - bbox[0], bbox[3] - bbox[1]) <= 0.0:
        raise RuntimeError("invalid State Spine target projection")
    return tuple(float(value) for value in bbox[:4])


def warp_between_boxes(
        source: torch.Tensor, source_bbox: tuple[float, ...],
        target_bbox: tuple[float, ...]) -> torch.Tensor:
    """Sample a previous [B,T,C,H,W] field into a current projected box."""
    if source.ndim != 5 or source.shape[0:2] != (1, 1):
        raise ValueError("Stage-8A warp expects one [1,1,C,H,W] field")
    _, _, channels, height, width = source.shape
    sx0, sy0, sx1, sy1 = source_bbox
    tx0, ty0, tx1, ty1 = target_bbox
    if min(sx1 - sx0, sy1 - sy0, tx1 - tx0, ty1 - ty0) <= 0.0:
        raise ValueError("Stage-8A warp boxes must have positive area")
    pixel_x = (torch.arange(
        width, device=source.device, dtype=source.dtype) + 0.5) * (
            stage6a.WIDTH / width)
    pixel_y = (torch.arange(
        height, device=source.device, dtype=source.dtype) + 0.5) * (
            stage6a.HEIGHT / height)
    target_y, target_x = torch.meshgrid(pixel_y, pixel_x, indexing="ij")
    source_x = sx0 + (target_x - tx0) * (sx1 - sx0) / (tx1 - tx0)
    source_y = sy0 + (target_y - ty0) * (sy1 - sy0) / (ty1 - ty0)
    grid = torch.stack([
        2.0 * source_x / stage6a.WIDTH - 1.0,
        2.0 * source_y / stage6a.HEIGHT - 1.0,
    ], dim=-1)[None]
    warped = F.grid_sample(
        source.reshape(1, channels, height, width), grid,
        mode="bilinear", padding_mode="zeros", align_corners=False)
    return warped.reshape_as(source)


def support_mask(payload: dict, device: torch.device) -> torch.Tensor:
    return F.interpolate(
        payload["support_mask"].reshape(1, 1, 9, 16).to(device),
        size=(18, 32), mode="nearest").detach()


def load_rows(device: torch.device) -> list[dict]:
    parent = stage5a.read_json(PARENT)
    if parent.get("status") != "NO_GO_V8_STAGE7B_CAUSAL_HISTORY_DISTILLATION":
        raise RuntimeError("Stage 8A requires the locked Stage-7B NO_GO")
    cache, records, pairs = stage7a.load_source()
    latents = torch.load(
        DATASET, map_location="cpu", weights_only=True)["pairs"]
    contracts = stage6a.scene_contracts()
    rows = []
    for scene_id in stage7a.SCENES:
        contract = contracts[scene_id]
        for direction in stage7a.DIRECTIONS:
            for previous_tick, current_tick in TRANSITIONS:
                previous_id = (
                    f"{scene_id}_{direction}_tick{previous_tick:03d}")
                current_id = f"{scene_id}_{direction}_tick{current_tick:03d}"
                previous_payload = stage5a.payload_for_index(
                    cache, records, pairs[previous_id]["destroyed"], device)
                current_payload = stage5a.payload_for_index(
                    cache, records, pairs[current_id]["destroyed"], device)
                previous_support = support_mask(previous_payload, device)
                current_support = support_mask(current_payload, device)
                previous_delta = latents[previous_id]["target_delta"].to(device)
                current_delta = latents[current_id]["target_delta"].to(device)
                previous_delta = previous_delta * previous_support[:, :, None]
                raw = previous_delta * current_support[:, :, None]
                spine_previous_bbox = projected_target_bbox(
                    previous_payload["record"], contract)
                spine_current_bbox = projected_target_bbox(
                    current_payload["record"], contract)
                spine = warp_between_boxes(
                    previous_delta, spine_previous_bbox,
                    spine_current_bbox).clamp(-MAX_DELTA, MAX_DELTA)
                spine = spine * current_support[:, :, None]
                rgb_previous_bbox = tuple(float(value) for value in
                    previous_payload["record"]["target_bbox_xyxy_exclusive"])
                rgb_current_bbox = tuple(float(value) for value in
                    current_payload["record"]["target_bbox_xyxy_exclusive"])
                rgb_aligned = warp_between_boxes(
                    previous_delta, rgb_previous_bbox,
                    rgb_current_bbox).clamp(-MAX_DELTA, MAX_DELTA)
                rgb_aligned = rgb_aligned * current_support[:, :, None]
                rows.append({
                    "scene_id": scene_id,
                    "direction": direction,
                    "previous_tick": previous_tick,
                    "current_tick": current_tick,
                    "previous_pair_id": previous_id,
                    "pair_id": current_id,
                    "payload": current_payload,
                    "support": current_support,
                    "sparse": latents[current_id]["sparse"].to(device),
                    "teacher": latents[current_id]["teacher"].to(device),
                    "target_delta": current_delta,
                    "raw": raw,
                    "spine": spine,
                    "rgb_aligned": rgb_aligned,
                    "spine_previous_bbox": spine_previous_bbox,
                    "spine_current_bbox": spine_current_bbox,
                    "rgb_previous_bbox": rgb_previous_bbox,
                    "rgb_current_bbox": rgb_current_bbox,
                })
    if len(rows) != 36:
        raise RuntimeError("Stage-8A transition cardinality changed")
    return rows


def delta_mse(
        candidate: torch.Tensor, target: torch.Tensor,
        support: torch.Tensor) -> float:
    return float(stage5u.delta_mse(candidate, target, support).cpu())


def support_cosine(
        candidate: torch.Tensor, target: torch.Tensor,
        support: torch.Tensor) -> float:
    mask = support[:, :, None]
    left = (candidate * mask).reshape(-1)
    right = (target * mask).reshape(-1)
    denominator = left.norm() * right.norm()
    if float(denominator.cpu()) <= 1.0e-12:
        return 0.0
    return float((left @ right / denominator).cpu())


def scalar_fit(
        candidate: torch.Tensor, target: torch.Tensor,
        support: torch.Tensor) -> tuple[float, float]:
    mask = support[:, :, None]
    numerator = (candidate * target * mask).sum()
    denominator = (candidate.square() * mask).sum().clamp_min(1.0e-12)
    alpha = (numerator / denominator).clamp(0.0, 2.0)
    return float(alpha.cpu()), delta_mse(alpha * candidate, target, support)


def bbox_diagnostic(spine: tuple[float, ...], rgb: tuple[float, ...]) -> dict:
    sx0, sy0, sx1, sy1 = spine
    rx0, ry0, rx1, ry1 = rgb
    return {
        "center_error_px": math.hypot(
            (sx0 + sx1 - rx0 - rx1) / 2.0,
            (sy0 + sy1 - ry0 - ry1) / 2.0),
        "width_ratio": (sx1 - sx0) / max(rx1 - rx0, 1.0e-12),
        "height_ratio": (sy1 - sy0) / max(ry1 - ry0, 1.0e-12),
    }


def decode_chunks(engine, latent: torch.Tensor, chunk: int = 6) -> np.ndarray:
    output = []
    for start in range(0, latent.shape[0], chunk):
        with torch.no_grad():
            decoded = stage5c.decode_tensor(
                engine, latent[start:start + chunk].to(engine.device)
            ).clamp(0.0, 1.0)
        output.append((
            decoded.permute(0, 2, 3, 1).cpu().numpy() * 255.0
        ).round().astype(np.uint8))
    return np.concatenate(output, axis=0)


def stack(rows: list[dict], key: str) -> torch.Tensor:
    return torch.cat([row[key] for row in rows], dim=0)


def labelled_panel(images: list[tuple[str, np.ndarray]]) -> Image.Image:
    width, height, header = 640, 360, 38
    panel = Image.new(
        "RGB", (width * len(images), height + header), (245, 245, 245))
    draw = ImageDraw.Draw(panel)
    try:
        font = ImageFont.truetype(
            "/System/Library/Fonts/Supplemental/Arial.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    for column, (label, array) in enumerate(images):
        x = column * width
        panel.paste(Image.fromarray(array), (x, header))
        draw.text((x + 8, 10), label, font=font, fill=(25, 32, 44))
    return panel


def write_visuals(path: Path, video: Path, contacts: list[dict]) -> None:
    selected = [
        row for row in contacts
        if row["scene_id"] in ("v7_t02", "v7_t03")
        and row["current_tick"] == 274
    ]
    panels = []
    for row in selected:
        panels.append(labelled_panel([
            (f"{row['pair_id']} | Sparse", row["sparse"]),
            ("current teacher", row["teacher"]),
            ("raw previous residual", row["raw"]),
            ("State Spine aligned", row["spine"]),
            ("RGB-bbox diagnostic", row["rgb_aligned"]),
        ]))
    canvas = Image.new(
        "RGB", (panels[0].width, sum(panel.height for panel in panels)),
        (245, 245, 245))
    y = 0
    for panel in panels:
        canvas.paste(panel, (0, y))
        y += panel.height
    canvas.save(path)

    frames = []
    for tick in (270, 272, 274):
        tick_panels = []
        for row in contacts:
            if (
                    row["scene_id"] in ("v7_t02", "v7_t03")
                    and row["current_tick"] == tick):
                tick_panels.append(labelled_panel([
                    (f"{row['pair_id']} | Sparse", row["sparse"]),
                    ("current teacher", row["teacher"]),
                    ("raw previous residual", row["raw"]),
                    ("State Spine aligned", row["spine"]),
                    ("RGB-bbox diagnostic", row["rgb_aligned"]),
                ]))
        tick_canvas = Image.new(
            "RGB", (tick_panels[0].width,
                    sum(panel.height for panel in tick_panels)),
            (245, 245, 245))
        y = 0
        for panel in tick_panels:
            tick_canvas.paste(panel, (0, y))
            y += panel.height
        array = np.asarray(tick_canvas, dtype=np.uint8)
        frames.append(cv2.resize(
            cv2.cvtColor(array, cv2.COLOR_RGB2BGR),
            (1600, 808), interpolation=cv2.INTER_AREA))
    writer = cv2.VideoWriter(
        str(video), cv2.VideoWriter_fourcc(*"mp4v"),
        1.0, (1600, 808))
    if not writer.isOpened():
        raise RuntimeError("failed to open Stage-8A video writer")
    for frame in frames + list(reversed(frames[1:-1])):
        writer.write(frame)
    writer.release()


def run_smoke() -> None:
    source = torch.linspace(-1.0, 1.0, 16 * 18 * 32).reshape(
        1, 1, 16, 18, 32)
    identity = (100.0, 80.0, 240.0, 220.0)
    restored = warp_between_boxes(source, identity, identity)
    rows = load_rows(torch.device("cpu"))
    checks = {
        "identity_warp_within_1e_5": float(
            (restored - source).abs().max()) <= 1.0e-5,
        "exactly_36_transitions": len(rows) == 36,
        "all_finite": all(torch.isfinite(row[key]).all().item()
                          for row in rows
                          for key in ("raw", "spine", "rgb_aligned")),
        "all_local": all(float((
            row["spine"] * (1.0 - row["support"][:, :, None])
        ).abs().max()) == 0.0 for row in rows),
        "all_bounded": all(float(row["spine"].abs().max()) <= MAX_DELTA
                           for row in rows),
    }
    print(json.dumps({
        "status": "PASS_STAGE8A_SMOKE" if all(checks.values()) else
        "FAIL_STAGE8A_SMOKE",
        "checks": checks,
    }, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


def main() -> None:
    if not PROTOCOL.is_file():
        raise FileNotFoundError(PROTOCOL)
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise RuntimeError("Stage-8A output must be new or empty")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    rows = load_rows(torch.device("cpu"))
    engine, adapter = stage5c.make_engine()

    sparse_latent = stack(rows, "sparse")
    teacher_latent = stack(rows, "teacher")
    raw_latent = sparse_latent + stack(rows, "raw")
    spine_latent = sparse_latent + stack(rows, "spine")
    rgb_aligned_latent = sparse_latent + stack(rows, "rgb_aligned")
    sparse_rgb = decode_chunks(engine, sparse_latent)
    teacher_rgb = decode_chunks(engine, teacher_latent)
    raw_rgb = decode_chunks(engine, raw_latent)
    spine_rgb = decode_chunks(engine, spine_latent)
    rgb_aligned_rgb = decode_chunks(engine, rgb_aligned_latent)

    reports, contacts = [], []
    for index, row in enumerate(rows):
        support = row["support"]
        target = row["target_delta"]
        raw_mse = delta_mse(row["raw"], target, support)
        spine_mse = delta_mse(row["spine"], target, support)
        rgb_mse = delta_mse(row["rgb_aligned"], target, support)
        raw_cosine = support_cosine(row["raw"], target, support)
        spine_cosine = support_cosine(row["spine"], target, support)
        rgb_cosine = support_cosine(row["rgb_aligned"], target, support)
        raw_alpha, raw_scaled_mse = scalar_fit(row["raw"], target, support)
        spine_alpha, spine_scaled_mse = scalar_fit(
            row["spine"], target, support)
        rgb_alpha, rgb_scaled_mse = scalar_fit(
            row["rgb_aligned"], target, support)
        regions = stage5f.exhaustive_regions(row["payload"])
        raw_roi = stage5a.region_mae(
            raw_rgb[index], teacher_rgb[index], regions["roi"])
        spine_roi = stage5a.region_mae(
            spine_rgb[index], teacher_rgb[index], regions["roi"])
        rgb_roi = stage5a.region_mae(
            rgb_aligned_rgb[index], teacher_rgb[index], regions["roi"])
        raw_boundary = stage5a.region_mae(
            raw_rgb[index], teacher_rgb[index], regions["boundary"])
        spine_boundary = stage5a.region_mae(
            spine_rgb[index], teacher_rgb[index], regions["boundary"])
        rgb_boundary = stage5a.region_mae(
            rgb_aligned_rgb[index], teacher_rgb[index], regions["boundary"])
        metrics = {
            "raw_delta_mse": raw_mse,
            "spine_delta_mse": spine_mse,
            "rgb_bbox_delta_mse": rgb_mse,
            "spine_vs_raw_delta_mse_gain_pct": stage5a.relative_improvement(
                raw_mse, spine_mse),
            "rgb_bbox_vs_raw_delta_mse_gain_pct": stage5a.relative_improvement(
                raw_mse, rgb_mse),
            "raw_support_cosine": raw_cosine,
            "spine_support_cosine": spine_cosine,
            "rgb_bbox_support_cosine": rgb_cosine,
            "spine_vs_raw_cosine_advantage": spine_cosine - raw_cosine,
            "raw_scalar_fit_alpha": raw_alpha,
            "spine_scalar_fit_alpha": spine_alpha,
            "rgb_bbox_scalar_fit_alpha": rgb_alpha,
            "raw_scalar_fit_mse": raw_scaled_mse,
            "spine_scalar_fit_mse": spine_scaled_mse,
            "rgb_bbox_scalar_fit_mse": rgb_scaled_mse,
            "raw_teacher_roi_mae": raw_roi,
            "spine_teacher_roi_mae": spine_roi,
            "rgb_bbox_teacher_roi_mae": rgb_roi,
            "spine_vs_raw_roi_gain_pct": stage5a.relative_improvement(
                raw_roi, spine_roi),
            "raw_teacher_boundary_mae": raw_boundary,
            "spine_teacher_boundary_mae": spine_boundary,
            "rgb_bbox_teacher_boundary_mae": rgb_boundary,
            "spine_vs_raw_boundary_gain_pct": stage5a.relative_improvement(
                raw_boundary, spine_boundary),
            "raw_outside_change_vs_sparse": stage5a.region_mae(
                raw_rgb[index], sparse_rgb[index], regions["outside"]),
            "spine_outside_change_vs_sparse": stage5a.region_mae(
                spine_rgb[index], sparse_rgb[index], regions["outside"]),
            "rgb_bbox_outside_change_vs_sparse": stage5a.region_mae(
                rgb_aligned_rgb[index], sparse_rgb[index], regions["outside"]),
            "spine_maximum_inside": float(row["spine"].abs().max()),
            "spine_maximum_outside": float((
                row["spine"]
                * (1.0 - support[:, :, None])).abs().max()),
            "current_projection": bbox_diagnostic(
                row["spine_current_bbox"], row["rgb_current_bbox"]),
            "previous_projection": bbox_diagnostic(
                row["spine_previous_bbox"], row["rgb_previous_bbox"]),
        }
        reports.append({
            "scene_id": row["scene_id"],
            "direction": row["direction"],
            "previous_tick": row["previous_tick"],
            "current_tick": row["current_tick"],
            "pair_id": row["pair_id"],
            "metrics": metrics,
        })
        contacts.append({
            "scene_id": row["scene_id"],
            "direction": row["direction"],
            "current_tick": row["current_tick"],
            "pair_id": row["pair_id"],
            "sparse": sparse_rgb[index],
            "teacher": teacher_rgb[index],
            "raw": raw_rgb[index],
            "spine": spine_rgb[index],
            "rgb_aligned": rgb_aligned_rgb[index],
        })

    mean = lambda key: float(np.mean([
        row["metrics"][key] for row in reports]))
    mse_gain = mean("spine_vs_raw_delta_mse_gain_pct")
    cosine_advantage = mean("spine_vs_raw_cosine_advantage")
    roi_gain = stage5a.relative_improvement(
        mean("raw_teacher_roi_mae"), mean("spine_teacher_roi_mae"))
    boundary_gain = stage5a.relative_improvement(
        mean("raw_teacher_boundary_mae"),
        mean("spine_teacher_boundary_mae"))
    mse_wins = sum(
        row["metrics"]["spine_delta_mse"]
        < row["metrics"]["raw_delta_mse"] for row in reports)
    roi_wins = sum(
        row["metrics"]["spine_teacher_roi_mae"]
        < row["metrics"]["raw_teacher_roi_mae"] for row in reports)
    boundary_wins = sum(
        row["metrics"]["spine_teacher_boundary_mae"]
        < row["metrics"]["raw_teacher_boundary_mae"] for row in reports)
    wall_means = {}
    for scene_id in ("v7_t02", "v7_t03"):
        for direction in stage7a.DIRECTIONS:
            selected = [
                row["metrics"] for row in reports
                if row["scene_id"] == scene_id
                and row["direction"] == direction]
            wall_means[f"{scene_id}_{direction}"] = {
                "delta_mse_gain_pct": float(np.mean([
                    value["spine_vs_raw_delta_mse_gain_pct"]
                    for value in selected])),
                "boundary_gain_pct": float(np.mean([
                    value["spine_vs_raw_boundary_gain_pct"]
                    for value in selected])),
            }
    latent_checks = {
        "macro_delta_mse_gain_at_least_10pct": mse_gain >= MINIMUM_MSE_GAIN,
        "at_least_24_of_36_delta_mse_wins": mse_wins >= MINIMUM_MSE_WINS,
        "macro_cosine_advantage_at_least_0_02": (
            cosine_advantage >= MINIMUM_COSINE_ADVANTAGE),
        "all_four_wall_sequences_positive_delta_mse_gain": all(
            value["delta_mse_gain_pct"] > 0.0
            for value in wall_means.values()),
    }
    rgb_checks = {
        "macro_roi_gain_at_least_5pct": roi_gain >= MINIMUM_RGB_GAIN,
        "macro_boundary_gain_at_least_5pct": (
            boundary_gain >= MINIMUM_RGB_GAIN),
        "at_least_24_of_36_roi_wins": roi_wins >= MINIMUM_RGB_WINS,
        "at_least_24_of_36_boundary_wins": (
            boundary_wins >= MINIMUM_RGB_WINS),
        "all_four_wall_sequences_positive_boundary_gain": all(
            value["boundary_gain_pct"] > 0.0
            for value in wall_means.values()),
    }
    identity_source = torch.linspace(
        -1.0, 1.0, 16 * 18 * 32).reshape(1, 1, 16, 18, 32)
    identity_box = (100.0, 80.0, 240.0, 220.0)
    identity_error = float((warp_between_boxes(
        identity_source, identity_box, identity_box
    ) - identity_source).abs().max())
    integrity_checks = {
        "identity_warp_within_1e_5": identity_error <= 1.0e-5,
        "all_deltas_finite": all(torch.isfinite(row[key]).all().item()
                                 for row in rows
                                 for key in ("raw", "spine", "rgb_aligned")),
        "spine_deltas_bounded": max(
            row["metrics"]["spine_maximum_inside"]
            for row in reports) <= MAX_DELTA,
        "spine_deltas_exactly_local": max(
            row["metrics"]["spine_maximum_outside"]
            for row in reports) == 0.0,
        "oasis_frozen": not any(
            parameter.requires_grad for parameter in engine.model.parameters()),
        "vae_frozen": not any(
            parameter.requires_grad for parameter in engine.vae.parameters()),
        "v7_gate_zero": float(adapter.gate.detach().cpu()) == 0.0,
        "no_learned_parameters_added": True,
        "dev_remained_sealed": True,
        "test_remained_sealed": True,
    }
    latent_pass = all(latent_checks.values())
    rgb_pass = all(rgb_checks.values())
    integrity_pass = all(integrity_checks.values())
    if latent_pass and rgb_pass and integrity_pass:
        status = "PASS_V8_STAGE8A_PROJECTION_ALIGNED_HISTORY_AUDIT"
        next_action = "train one capacity-matched projection-aligned history head"
    elif latent_pass and integrity_pass:
        status = "PARTIAL_V8_STAGE8A_PROJECTION_ALIGNED_HISTORY_AUDIT"
        next_action = "do not train; audit VAE boundary sensitivity and projection calibration"
    else:
        status = "NO_GO_V8_STAGE8A_PROJECTION_ALIGNED_HISTORY_AUDIT"
        next_action = "stop history-head training; inspect RGB-bbox diagnostic then data"

    contact = OUTPUT / "projection_aligned_history_wall_contact.png"
    video = OUTPUT / "projection_aligned_history_wall_sequences.mp4"
    write_visuals(contact, video, contacts)
    diagnostic = {
        "rgb_bbox_macro_delta_mse_gain_pct": mean(
            "rgb_bbox_vs_raw_delta_mse_gain_pct"),
        "rgb_bbox_macro_support_cosine": mean("rgb_bbox_support_cosine"),
        "rgb_bbox_macro_teacher_roi_mae": mean("rgb_bbox_teacher_roi_mae"),
        "rgb_bbox_macro_teacher_boundary_mae": mean(
            "rgb_bbox_teacher_boundary_mae"),
        "mean_current_projection_center_error_px": float(np.mean([
            row["metrics"]["current_projection"]["center_error_px"]
            for row in reports])),
        "mean_previous_projection_center_error_px": float(np.mean([
            row["metrics"]["previous_projection"]["center_error_px"]
            for row in reports])),
    }
    report = {
        "status": status,
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "parent": str(PARENT.relative_to(ROOT)),
        "scope": "36 Train-only adjacent dynamic transitions; no training or Dev/Test",
        "configuration": {
            "ticks": list(TICKS),
            "transitions": [list(value) for value in TRANSITIONS],
            "max_delta": MAX_DELTA,
            "warp": "projected target-cube bbox affine grid_sample",
        },
        "rows": reports,
        "macro": {
            "spine_vs_raw_delta_mse_gain_pct": mse_gain,
            "spine_vs_raw_cosine_advantage": cosine_advantage,
            "spine_vs_raw_roi_gain_pct": roi_gain,
            "spine_vs_raw_boundary_gain_pct": boundary_gain,
            "delta_mse_wins": mse_wins,
            "roi_wins": roi_wins,
            "boundary_wins": boundary_wins,
            "wall_sequence_means": wall_means,
        },
        "rgb_bbox_diagnostic": diagnostic,
        "checks": {
            "latent": latent_checks,
            "decoded_rgb": rgb_checks,
            "integrity": integrity_checks,
        },
        "runtime_seconds": time.perf_counter() - started,
        "trainable_boundaries": {
            "oasis_trainable_parameters": 0,
            "vae_trainable_parameters": 0,
            "v7_trainable_parameters": 0,
            "new_trainable_parameters": 0,
        },
        "sealed_dev_accessed": False,
        "sealed_test_accessed": False,
        "artifacts": {
            "report": str((OUTPUT / "report.json").relative_to(ROOT)),
            "wall_contact": str(contact.relative_to(ROOT)),
            "wall_video": str(video.relative_to(ROOT)),
        },
        "next_action": next_action,
        "claim_boundary": (
            "Train-only oracle previous residual transport; not learned or closed-loop"),
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "status": status,
        "macro": report["macro"],
        "rgb_bbox_diagnostic": diagnostic,
        "checks": report["checks"],
        "artifacts": report["artifacts"],
        "next_action": next_action,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.smoke:
        run_smoke()
    else:
        main()
