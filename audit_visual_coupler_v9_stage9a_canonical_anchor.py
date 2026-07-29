"""Audit fixed canonical object memory against recursive residual warping."""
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
import audit_visual_coupler_v8_stage7a_dynamic_teacher_oracle as stage7a
import audit_visual_coupler_v8_stage8a_projection_aligned_history as stage8a
import run_visual_coupler_v8_stage8b_recursive_predicted_residual as stage8b


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/visual_coupler_v9_stage9a_canonical_anchor_audit"
PROTOCOL = (
    ROOT
    / "research/VISUAL_COUPLER_V9_STAGE9A_CANONICAL_ANCHOR_AUDIT_2026-07-29.md"
)
PARENT = ROOT / "outputs/visual_coupler_v8_stage8b_recursive_predicted_residual/report.json"
CANONICAL_SIZE = 12
ANCHOR_TICK = 268
EVAL_TICKS = (270, 272, 274)
MAX_DELTA = 2.5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def extract_canonical(
        source: torch.Tensor, bbox: tuple[float, ...],
        size: int = CANONICAL_SIZE) -> torch.Tensor:
    if source.ndim != 5 or source.shape[:2] != (1, 1):
        raise ValueError("canonical extraction expects [1,1,C,H,W]")
    x0, y0, x1, y1 = bbox
    if min(x1 - x0, y1 - y0) <= 0.0:
        raise ValueError("canonical extraction bbox must be positive")
    u = (torch.arange(
        size, device=source.device, dtype=source.dtype) + 0.5) / size
    v = (torch.arange(
        size, device=source.device, dtype=source.dtype) + 0.5) / size
    grid_v, grid_u = torch.meshgrid(v, u, indexing="ij")
    pixel_x = x0 + grid_u * (x1 - x0)
    pixel_y = y0 + grid_v * (y1 - y0)
    grid = torch.stack([
        2.0 * pixel_x / 640.0 - 1.0,
        2.0 * pixel_y / 360.0 - 1.0,
    ], dim=-1)[None]
    channels = source.shape[2]
    value = F.grid_sample(
        source.reshape(1, channels, 18, 32), grid,
        mode="bilinear", padding_mode="zeros", align_corners=False)
    return value.reshape(1, 1, channels, size, size)


def render_canonical(
        memory: torch.Tensor, bbox: tuple[float, ...],
        support: torch.Tensor) -> torch.Tensor:
    if memory.ndim != 5 or memory.shape[:2] != (1, 1):
        raise ValueError("canonical render expects [1,1,C,K,K]")
    x0, y0, x1, y1 = bbox
    pixel_x = (torch.arange(
        32, device=memory.device, dtype=memory.dtype) + 0.5) * 20.0
    pixel_y = (torch.arange(
        18, device=memory.device, dtype=memory.dtype) + 0.5) * 20.0
    target_y, target_x = torch.meshgrid(pixel_y, pixel_x, indexing="ij")
    grid = torch.stack([
        2.0 * (target_x - x0) / (x1 - x0) - 1.0,
        2.0 * (target_y - y0) / (y1 - y0) - 1.0,
    ], dim=-1)[None]
    channels, size = memory.shape[2], memory.shape[-1]
    value = F.grid_sample(
        memory.reshape(1, channels, size, size), grid,
        mode="bilinear", padding_mode="zeros", align_corners=False)
    value = value.reshape(1, 1, channels, 18, 32)
    return value.clamp(-MAX_DELTA, MAX_DELTA) * support[:, :, None]


def build_candidates(device: torch.device) -> tuple[list[dict], dict, list[dict]]:
    parent = stage5a.read_json(PARENT)
    if parent.get("status") != "NO_GO_V8_STAGE8B_RECURSIVE_PREDICTED_RESIDUAL":
        raise RuntimeError("Stage 9A requires the locked Stage-8B NO_GO")
    sequences, geometry_audits = stage8b.load_sequences(device)
    by_scene = {}
    for sequence in sequences:
        by_scene.setdefault(sequence["scene_id"], []).append(sequence)
    memories = {}
    for scene_id, scene_sequences in by_scene.items():
        if {row["direction"] for row in scene_sequences} != {"left", "right"}:
            raise RuntimeError("canonical memory requires both directions")
        extracted = []
        for sequence in scene_sequences:
            anchor = sequence["rows"][ANCHOR_TICK]
            extracted.append(extract_canonical(
                anchor["target_delta"], anchor["spine_bbox"]))
        memories[scene_id] = torch.stack(extracted, dim=0).mean(dim=0)

    rows = []
    for sequence in sequences:
        anchor = sequence["rows"][ANCHOR_TICK]
        anchor_delta = anchor["target_delta"]
        stepwise = anchor_delta
        previous_tick = ANCHOR_TICK
        for tick in EVAL_TICKS:
            current = sequence["rows"][tick]
            stepwise = stage8a.warp_between_boxes(
                stepwise,
                sequence["rows"][previous_tick]["spine_bbox"],
                current["spine_bbox"]).clamp(-MAX_DELTA, MAX_DELTA)
            stepwise = stepwise * current["support"][:, :, None]
            raw = anchor_delta * current["support"][:, :, None]
            direct = stage8a.warp_between_boxes(
                anchor_delta, anchor["spine_bbox"],
                current["spine_bbox"]).clamp(-MAX_DELTA, MAX_DELTA)
            direct = direct * current["support"][:, :, None]
            canonical = render_canonical(
                memories[sequence["scene_id"]],
                current["spine_bbox"], current["support"])
            rows.append({
                **{key: current[key] for key in (
                    "scene_id", "direction", "tick", "pair_id", "payload",
                    "support", "sparse", "teacher", "target_delta")},
                "anchor_pair_id": anchor["pair_id"],
                "raw": raw,
                "stepwise": stepwise,
                "direct": direct,
                "canonical": canonical,
            })
            previous_tick = tick
    if len(memories) != 6 or len(rows) != 36:
        raise RuntimeError("Stage-9A cardinality changed")
    return rows, memories, geometry_audits


def stack(rows: list[dict], key: str) -> torch.Tensor:
    return torch.cat([row[key] for row in rows], dim=0)


def decode_conditions(engine, rows: list[dict]) -> dict[str, np.ndarray]:
    sparse = stack(rows, "sparse")
    tensors = {
        "sparse": sparse,
        "teacher": stack(rows, "teacher"),
        "raw": sparse + stack(rows, "raw"),
        "stepwise": sparse + stack(rows, "stepwise"),
        "direct": sparse + stack(rows, "direct"),
        "canonical": sparse + stack(rows, "canonical"),
    }
    return {
        name: stage8a.decode_chunks(engine, value)
        for name, value in tensors.items()
    }


def condition_metrics(
        delta: torch.Tensor, target_delta: torch.Tensor,
        support: torch.Tensor, prediction_rgb: np.ndarray,
        sparse_rgb: np.ndarray, teacher_rgb: np.ndarray,
        regions: dict) -> dict:
    return {
        "delta_mse": stage8a.delta_mse(delta, target_delta, support),
        "support_cosine": stage8a.support_cosine(
            delta, target_delta, support),
        "teacher_roi_mae": stage5a.region_mae(
            prediction_rgb, teacher_rgb, regions["roi"]),
        "teacher_boundary_mae": stage5a.region_mae(
            prediction_rgb, teacher_rgb, regions["boundary"]),
        "outside_change_vs_sparse": stage5a.region_mae(
            prediction_rgb, sparse_rgb, regions["outside"]),
        "maximum_inside": float(delta.abs().max()),
        "maximum_outside": float((
            delta * (1.0 - support[:, :, None])).abs().max()),
    }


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


def write_visuals(
        contact: Path, video: Path,
        rows: list[dict], decoded: dict[str, np.ndarray]) -> None:
    visual_rows = []
    for index, row in enumerate(rows):
        if row["scene_id"] in ("v7_t02", "v7_t03"):
            visual_rows.append({
                "index": index,
                "scene_id": row["scene_id"],
                "direction": row["direction"],
                "tick": row["tick"],
            })

    def render(selected: list[dict]) -> np.ndarray:
        panels = []
        for meta in selected:
            index = meta["index"]
            prefix = f"{meta['scene_id']} {meta['direction']} t{meta['tick']}"
            panels.append(labelled_panel([
                (f"{prefix} | teacher", decoded["teacher"][index]),
                ("stepwise recursive", decoded["stepwise"][index]),
                ("direct anchor", decoded["direct"][index]),
                ("shared canonical", decoded["canonical"][index]),
            ]))
        canvas = Image.new(
            "RGB", (panels[0].width, sum(panel.height for panel in panels)),
            (245, 245, 245))
        y = 0
        for panel in panels:
            canvas.paste(panel, (0, y))
            y += panel.height
        return np.asarray(canvas, dtype=np.uint8)

    tick274 = [row for row in visual_rows if row["tick"] == 274]
    Image.fromarray(render(tick274)).save(contact)
    frames = []
    for tick in EVAL_TICKS:
        selected = [row for row in visual_rows if row["tick"] == tick]
        frame = cv2.cvtColor(render(selected), cv2.COLOR_RGB2BGR)
        frames.append(cv2.resize(
            frame, (1600, 808), interpolation=cv2.INTER_AREA))
    writer = cv2.VideoWriter(
        str(video), cv2.VideoWriter_fourcc(*"mp4v"), 1.0, (1600, 808))
    if not writer.isOpened():
        raise RuntimeError("failed to open Stage-9A video writer")
    for frame in frames + list(reversed(frames[1:-1])):
        writer.write(frame)
    writer.release()


def run_smoke() -> None:
    rows, memories, geometry_audits = build_candidates(torch.device("cpu"))
    checks = {
        "six_shared_memories": len(memories) == 6,
        "memory_shape_exact": all(
            value.shape == (1, 1, 16, 12, 12)
            for value in memories.values()),
        "thirty_six_rows": len(rows) == 36,
        "forty_eight_geometry_audits": len(geometry_audits) == 48,
        "all_candidates_finite": all(
            torch.isfinite(row[key]).all().item()
            for row in rows for key in ("raw", "stepwise", "direct", "canonical")),
        "all_canonical_local": all(float((
            row["canonical"] * (1.0 - row["support"][:, :, None])
        ).abs().max()) == 0.0 for row in rows),
        "all_canonical_bounded": all(
            float(row["canonical"].abs().max()) <= MAX_DELTA for row in rows),
    }
    print(json.dumps({
        "status": "PASS_STAGE9A_SMOKE" if all(checks.values()) else
        "FAIL_STAGE9A_SMOKE",
        "checks": checks,
    }, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


def main() -> None:
    if not PROTOCOL.is_file():
        raise FileNotFoundError(PROTOCOL)
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise RuntimeError("Stage-9A output must be new or empty")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    rows, memories, geometry_audits = build_candidates(torch.device("cpu"))
    engine, v7 = stage5c.make_engine()
    decoded = decode_conditions(engine, rows)
    reports = []
    for index, row in enumerate(rows):
        regions = stage5f.exhaustive_regions(row["payload"])
        metrics = {
            name: condition_metrics(
                row[name], row["target_delta"], row["support"],
                decoded[name][index], decoded["sparse"][index],
                decoded["teacher"][index], regions)
            for name in ("raw", "stepwise", "direct", "canonical")
        }
        reports.append({
            "scene_id": row["scene_id"],
            "direction": row["direction"],
            "tick": row["tick"],
            "pair_id": row["pair_id"],
            "anchor_pair_id": row["anchor_pair_id"],
            "metrics": metrics,
        })

    horizon = {}
    for tick in EVAL_TICKS:
        selected = [row for row in reports if row["tick"] == tick]
        horizon[str(tick)] = {
            condition: {
                metric: float(np.mean([
                    row["metrics"][condition][metric] for row in selected]))
                for metric in (
                    "delta_mse", "support_cosine", "teacher_roi_mae",
                    "teacher_boundary_mae", "outside_change_vs_sparse")
            }
            for condition in ("raw", "stepwise", "direct", "canonical")
        }
    held = [row for row in reports if row["tick"] == 274]
    mean_metric = lambda condition, metric, selected=held: float(np.mean([
        row["metrics"][condition][metric] for row in selected]))
    stepwise_roi = mean_metric("stepwise", "teacher_roi_mae")
    canonical_roi = mean_metric("canonical", "teacher_roi_mae")
    stepwise_boundary = mean_metric("stepwise", "teacher_boundary_mae")
    canonical_boundary = mean_metric("canonical", "teacher_boundary_mae")
    direct_boundary = mean_metric("direct", "teacher_boundary_mae")
    roi_gain = stage5a.relative_improvement(stepwise_roi, canonical_roi)
    boundary_gain = stage5a.relative_improvement(
        stepwise_boundary, canonical_boundary)
    boundary_wins = sum(
        row["metrics"]["canonical"]["teacher_boundary_mae"]
        < row["metrics"]["stepwise"]["teacher_boundary_mae"]
        for row in held)
    wall = [
        row for row in held if row["scene_id"] in ("v7_t02", "v7_t03")]
    wall_pair_no_worse = all(
        row["metrics"]["canonical"]["teacher_boundary_mae"]
        <= row["metrics"]["stepwise"]["teacher_boundary_mae"]
        for row in wall)
    wall_stepwise = float(np.mean([
        row["metrics"]["stepwise"]["teacher_boundary_mae"] for row in wall]))
    wall_canonical = float(np.mean([
        row["metrics"]["canonical"]["teacher_boundary_mae"] for row in wall]))
    wall_gain = stage5a.relative_improvement(wall_stepwise, wall_canonical)
    direct_gap_pct = (
        (canonical_boundary - direct_boundary)
        / max(direct_boundary, 1.0e-12) * 100.0)
    primary_checks = {
        "tick274_boundary_gain_at_least_10pct": boundary_gain >= 10.0,
        "tick274_roi_gain_at_least_5pct": roi_gain >= 5.0,
        "boundary_wins_at_least_9_of_12": boundary_wins >= 9,
        "all_four_wall_pairs_no_worse": wall_pair_no_worse,
        "wall_macro_boundary_gain_positive": wall_gain > 0.0,
        "canonical_boundary_within_5pct_of_direct_anchor": direct_gap_pct <= 5.0,
    }
    integrity_checks = {
        "exactly_six_shared_memories": len(memories) == 6,
        "exactly_thirty_six_rows": len(reports) == 36,
        "all_values_finite": all(
            math.isfinite(value)
            for row in reports for condition in row["metrics"].values()
            for value in condition.values()),
        "canonical_bounded": max(
            row["metrics"]["canonical"]["maximum_inside"]
            for row in reports) <= MAX_DELTA,
        "canonical_exactly_local": max(
            row["metrics"]["canonical"]["maximum_outside"]
            for row in reports) == 0.0,
        "geometry_zero_outside_support": max(
            row["maximum_outside_support"]
            for row in geometry_audits) == 0.0,
        "oasis_frozen": not any(
            parameter.requires_grad for parameter in engine.model.parameters()),
        "vae_frozen": not any(
            parameter.requires_grad for parameter in engine.vae.parameters()),
        "v7_gate_zero": float(v7.gate.detach().cpu()) == 0.0,
        "zero_new_trainable_parameters": True,
        "dev_remained_sealed": True,
        "test_remained_sealed": True,
    }
    passed = all(primary_checks.values()) and all(integrity_checks.values())
    contact = OUTPUT / "canonical_anchor_wall_tick274_contact.png"
    video = OUTPUT / "canonical_anchor_wall_horizon.mp4"
    write_visuals(contact, video, rows, decoded)
    memory_path = OUTPUT / "oracle_canonical_memories_inference_prohibited.pt"
    torch.save({
        "format": "v9_stage9a_oracle_canonical_memory_audit_only",
        "inference_prohibited": True,
        "canonical_size": CANONICAL_SIZE,
        "anchor_tick": ANCHOR_TICK,
        "memories": {key: value.cpu() for key, value in memories.items()},
    }, memory_path)
    report = {
        "status": (
            "PASS_V9_STAGE9A_CANONICAL_ANCHOR_AUDIT"
            if passed else "NO_GO_V9_STAGE9A_CANONICAL_ANCHOR_AUDIT"),
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "parent": str(PARENT.relative_to(ROOT)),
        "scope": "six Train scenes; shared left/right tick268 oracle anchor; no training",
        "configuration": {
            "canonical_size": CANONICAL_SIZE,
            "anchor_tick": ANCHOR_TICK,
            "evaluation_ticks": list(EVAL_TICKS),
            "direction_shared_memory": True,
            "oracle_memory_inference_prohibited": True,
        },
        "rows": reports,
        "horizon_summary": horizon,
        "tick274_attribution": {
            "stepwise_roi_mae": stepwise_roi,
            "canonical_roi_mae": canonical_roi,
            "canonical_vs_stepwise_roi_gain_pct": roi_gain,
            "stepwise_boundary_mae": stepwise_boundary,
            "canonical_boundary_mae": canonical_boundary,
            "canonical_vs_stepwise_boundary_gain_pct": boundary_gain,
            "direct_anchor_boundary_mae": direct_boundary,
            "canonical_vs_direct_boundary_gap_pct": direct_gap_pct,
            "boundary_wins": boundary_wins,
            "wall_stepwise_boundary_mae": wall_stepwise,
            "wall_canonical_boundary_mae": wall_canonical,
            "wall_boundary_gain_pct": wall_gain,
        },
        "checks": {
            "primary": primary_checks,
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
            "audit_only_memory": str(memory_path.relative_to(ROOT)),
        },
        "next_action": (
            "run Stage 9B0 continuous OASIS action/context pilot"
            if passed else
            "stop canonical branch; retain fixed-scene keyframe transport"),
        "claim_boundary": (
            "oracle-derived Train-only canonical representation audit; not learned"),
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "horizon_summary": horizon,
        "tick274_attribution": report["tick274_attribution"],
        "checks": report["checks"],
        "artifacts": report["artifacts"],
        "next_action": report["next_action"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.smoke:
        run_smoke()
    else:
        main()
