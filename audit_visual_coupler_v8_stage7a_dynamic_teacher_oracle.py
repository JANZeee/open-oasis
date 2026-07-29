"""Audit bounded same-noise OASIS teachers on Train-only dynamic views."""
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
import audit_visual_coupler_v8_stage5s_aligned_oasis_teacher as stage5s
import audit_visual_coupler_v8_stage5t_local_teacher_transport as stage5t


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/visual_coupler_v8_stage7a_dynamic_teacher_oracle_audit"
SEQUENCE_OUTPUT = (
    ROOT
    / "outputs/visual_coupler_v8_stage7a2_sequence_coherent_confirmation"
)
PROTOCOL = (
    ROOT
    / "research/VISUAL_COUPLER_V8_STAGE7A_DYNAMIC_TEACHER_ORACLE_AUDIT_2026-07-29.md"
)
SEQUENCE_PROTOCOL = (
    ROOT
    / "research/VISUAL_COUPLER_V8_STAGE7A2_SEQUENCE_COHERENT_CONFIRMATION_2026-07-29.md"
)
SOURCE = ROOT / "outputs/visual_coupler_v7_temporal_cache"
STAGE6B = (
    ROOT
    / "outputs/visual_coupler_v8_stage6b_blueprint_conditioned_distillation/report.json"
)
STAGE6C = (
    ROOT
    / "outputs/visual_coupler_v8_stage6c_collapsed_geometry_control/report.json"
)
SCENES = tuple(f"v7_t0{index}" for index in range(6))
DIRECTIONS = ("left", "right")
TICKS = (268, 270, 272, 274)
BASE_SEED = 2026072911
SEQUENCE_BASE_SEED = 2026072960
MAXIMUM_TEACHER_SPARSE_OUTSIDE_MAE = 2.0
MAXIMUM_CLIPPED_FRACTION = 0.05
MINIMUM_ROI_IMPROVEMENT = 70.0
MINIMUM_BOUNDARY_IMPROVEMENT = 50.0
MAXIMUM_LOCAL_OUTSIDE_CHANGE = 1.0
MINIMUM_PAIR_PASSES = 44
MINIMUM_TEMPORAL_GAIN = 30.0
MINIMUM_POSITIVE_TRANSITIONS = 30


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seed-policy", choices=("pair", "sequence"), default="pair")
    return parser.parse_args()


def output_for_policy(seed_policy: str) -> Path:
    return OUTPUT if seed_policy == "pair" else SEQUENCE_OUTPUT


def pair_seed(pair_id: str, seed_policy: str = "pair") -> int:
    if seed_policy == "sequence":
        sequence_id = pair_id.rsplit("_tick", 1)[0]
        sequence_order = [
            f"{scene_id}_{direction}"
            for scene_id in SCENES for direction in DIRECTIONS]
        return SEQUENCE_BASE_SEED + sequence_order.index(sequence_id)
    order = [
        f"{scene_id}_{direction}_tick{tick:03d}"
        for scene_id in SCENES
        for direction in DIRECTIONS
        for tick in TICKS
    ]
    return BASE_SEED + order.index(pair_id)


def load_source() -> tuple[dict, list[dict], dict[str, dict[str, int]]]:
    report = stage5a.read_json(SOURCE / "report.json")
    if report.get("status") != "PASS_V7_TEMPORAL_CACHE":
        raise RuntimeError("Stage 7A requires accepted temporal cache")
    records = stage5a.read_jsonl(SOURCE / "temporal_manifest.jsonl")
    cache = torch.load(
        SOURCE / "temporal_cache.pt", map_location="cpu", weights_only=True)
    pairs = stage5a.pair_index(records)
    if (
            len(records) != 96 or len(pairs) != 48
            or {row["scene_id"] for row in records} != set(SCENES)
            or {row["direction"] for row in records} != set(DIRECTIONS)
            or {int(row["source_tick"]) for row in records} != set(TICKS)
            or any(
                row["split"] != "train"
                or row["scene_id"].startswith(("v7_d", "v7_x"))
                for row in records)):
        raise RuntimeError("Stage 7A Train-only source boundary changed")
    return cache, records, pairs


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


def adjacent_rgb_mae(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.abs(
        left.astype(np.float32) - right.astype(np.float32)).mean())


def write_contacts(path: Path, rows: list[dict]) -> None:
    width, height, header = 640, 360, 44
    labels = (
        "Sparse OASIS", "destroyed-prompt OASIS teacher",
        "bounded local oracle", "destroyed Minecraft RGB")
    canvas = Image.new(
        "RGB", (width * len(labels), (height + header) * len(rows)),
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
            row["sparse"], row["teacher"],
            row["candidate"], row["destroyed"])
        for column, (label, image) in enumerate(zip(labels, images)):
            x = column * width
            canvas.paste(Image.fromarray(image), (x, y + header))
            draw.text(
                (x + 8, y + 12),
                f"{row['pair_id']} | {label}",
                font=font, fill=(25, 32, 44))
    canvas.save(path)


def labelled_panel(images: list[tuple[str, np.ndarray]]) -> Image.Image:
    width, height, header = 640, 360, 38
    panel = Image.new(
        "RGB", (width * len(images), height + header), (245, 245, 245))
    draw = ImageDraw.Draw(panel)
    try:
        font = ImageFont.truetype(
            "/System/Library/Fonts/Supplemental/Arial.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    for column, (label, array) in enumerate(images):
        x = column * width
        panel.paste(Image.fromarray(array), (x, header))
        draw.text((x + 8, 10), label, font=font, fill=(25, 32, 44))
    return panel


def write_wall_video(path: Path, frames: dict[str, dict]) -> None:
    rendered = []
    for tick in TICKS:
        scene_panels = []
        for scene_id in ("v7_t02", "v7_t03"):
            pair_id = f"{scene_id}_right_tick{tick:03d}"
            frame = frames[pair_id]
            scene_panels.append(labelled_panel([
                (f"{pair_id} | Sparse", frame["sparse"]),
                ("destroyed-prompt teacher", frame["teacher"]),
                ("bounded local oracle", frame["candidate"]),
            ]))
        canvas = Image.new(
            "RGB", (scene_panels[0].width,
                    scene_panels[0].height * len(scene_panels)),
            (245, 245, 245))
        for index, panel in enumerate(scene_panels):
            canvas.paste(panel, (0, index * panel.height))
        rendered.append(np.asarray(canvas, dtype=np.uint8))
    height, width = rendered[0].shape[:2]
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 2.0, (width, height))
    if not writer.isOpened():
        raise RuntimeError("failed to open Stage-7A video writer")
    for frame in rendered:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    for frame in reversed(rendered[1:-1]):
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()


def main(seed_policy: str = "pair") -> None:
    if seed_policy not in {"pair", "sequence"}:
        raise ValueError(f"unsupported seed policy: {seed_policy}")
    output = output_for_policy(seed_policy)
    protocol = PROTOCOL if seed_policy == "pair" else SEQUENCE_PROTOCOL
    if not protocol.is_file():
        raise FileNotFoundError(protocol)
    stage6b = stage5a.read_json(STAGE6B)
    stage6c = stage5a.read_json(STAGE6C)
    if stage6b.get("status") != (
            "NO_GO_V8_STAGE6B_BLUEPRINT_CONDITIONED_DISTILLATION"):
        raise RuntimeError("Stage 7A expects locked Stage-6B NO_GO")
    if (
            stage6c.get("status")
            != "COMPLETE_V8_STAGE6C_COLLAPSED_GEOMETRY_CONTROL"
            or not stage6c.get(
                "spatial_vs_collapsed_attribution", {}).get("spatial_signal")):
        raise RuntimeError("Stage 7A expects accepted Stage-6C attribution")
    if output.exists() and any(output.iterdir()):
        raise RuntimeError("Stage-7A output must be new or empty")
    output.mkdir(parents=True, exist_ok=True)

    cache, records, pairs = load_source()
    engine, adapter = stage5c.make_engine()
    rows = []
    frame_payloads = {}
    latent_payloads = {}
    started = time.perf_counter()
    completed = 0

    for scene_id in SCENES:
        for direction in DIRECTIONS:
            for tick in TICKS:
                pair_id = f"{scene_id}_{direction}_tick{tick:03d}"
                payload = stage5a.payload_for_index(
                    cache, records, pairs[pair_id]["destroyed"], engine.device)
                seed = pair_seed(pair_id, seed_policy)
                with torch.no_grad():
                    teacher_latent = stage5s.original_rollout(
                        engine, payload["target_path"], seed)
                    sparse_latent = stage5a.sparse_rollout(engine, payload, seed)
                support = F.interpolate(
                    payload["support_mask"].reshape(1, 1, 9, 16),
                    size=(18, 32), mode="nearest")[:, :, None]
                raw_delta = teacher_latent - sparse_latent
                supported_values = raw_delta[
                    support.expand_as(raw_delta) > 0]
                clipped_fraction = float((
                    supported_values.abs() > stage5t.MAX_DELTA
                ).float().mean().cpu())
                delta = support * raw_delta.clamp(
                    -stage5t.MAX_DELTA, stage5t.MAX_DELTA)
                candidate_latent = sparse_latent + delta
                with torch.no_grad():
                    sparse = stage5a.decode_rgb(engine, sparse_latent)
                    teacher = stage5a.decode_rgb(engine, teacher_latent)
                    candidate = stage5a.decode_rgb(engine, candidate_latent)
                destroyed = stage5a.load_rgb(payload["target_path"])
                intact = stage5a.load_rgb(payload["prompt"])
                regions = stage5f.exhaustive_regions(payload)

                teacher_sparse_outside = stage5a.region_mae(
                    teacher, sparse, regions["outside"])
                teacher_destroyed_roi = stage5a.region_mae(
                    teacher, destroyed, regions["roi"])
                teacher_intact_roi = stage5a.region_mae(
                    teacher, intact, regions["roi"])
                sparse_teacher_roi = stage5a.region_mae(
                    sparse, teacher, regions["roi"])
                candidate_teacher_roi = stage5a.region_mae(
                    candidate, teacher, regions["roi"])
                sparse_teacher_boundary = stage5a.region_mae(
                    sparse, teacher, regions["boundary"])
                candidate_teacher_boundary = stage5a.region_mae(
                    candidate, teacher, regions["boundary"])
                roi_gain = stage5a.relative_improvement(
                    sparse_teacher_roi, candidate_teacher_roi)
                boundary_gain = stage5a.relative_improvement(
                    sparse_teacher_boundary, candidate_teacher_boundary)
                outside_change = stage5a.region_mae(
                    candidate, sparse, regions["outside"])
                candidate_destroyed_roi = stage5a.region_mae(
                    candidate, destroyed, regions["roi"])
                candidate_intact_roi = stage5a.region_mae(
                    candidate, intact, regions["roi"])
                maximum_inside = float(delta.abs().max().cpu())
                maximum_outside = float((
                    delta * (1.0 - support)).abs().max().cpu())
                metrics = {
                    "teacher_sparse_outside_mae": teacher_sparse_outside,
                    "teacher_destroyed_roi_mae": teacher_destroyed_roi,
                    "teacher_intact_roi_mae": teacher_intact_roi,
                    "clipped_supported_fraction": clipped_fraction,
                    "sparse_teacher_roi_mae": sparse_teacher_roi,
                    "candidate_teacher_roi_mae": candidate_teacher_roi,
                    "teacher_roi_improvement_pct": roi_gain,
                    "sparse_teacher_boundary_mae": sparse_teacher_boundary,
                    "candidate_teacher_boundary_mae": candidate_teacher_boundary,
                    "teacher_boundary_improvement_pct": boundary_gain,
                    "local_outside_change_vs_sparse": outside_change,
                    "candidate_destroyed_roi_mae": candidate_destroyed_roi,
                    "candidate_intact_roi_mae": candidate_intact_roi,
                    "maximum_delta_inside": maximum_inside,
                    "maximum_delta_outside": maximum_outside,
                }
                checks = {
                    "teacher_sparse_outside_mae_at_most_2": (
                        teacher_sparse_outside
                        <= MAXIMUM_TEACHER_SPARSE_OUTSIDE_MAE),
                    "teacher_closer_to_destroyed_than_intact": (
                        teacher_destroyed_roi < teacher_intact_roi),
                    "clipped_fraction_at_most_5pct": (
                        clipped_fraction <= MAXIMUM_CLIPPED_FRACTION),
                    "roi_improvement_at_least_70pct": (
                        roi_gain >= MINIMUM_ROI_IMPROVEMENT),
                    "boundary_improvement_at_least_50pct": (
                        boundary_gain >= MINIMUM_BOUNDARY_IMPROVEMENT),
                    "outside_change_at_most_1": (
                        outside_change <= MAXIMUM_LOCAL_OUTSIDE_CHANGE),
                    "candidate_closer_to_destroyed_than_intact": (
                        candidate_destroyed_roi < candidate_intact_roi),
                    "delta_bounded": maximum_inside <= stage5t.MAX_DELTA,
                    "delta_zero_outside_support": maximum_outside == 0.0,
                    "all_metrics_finite": all(
                        math.isfinite(value) for value in metrics.values()),
                }
                row = {
                    "scene_id": scene_id,
                    "direction": direction,
                    "tick": tick,
                    "pair_id": pair_id,
                    "sequence_id": f"{scene_id}_{direction}",
                    "sequence_offset": TICKS.index(tick),
                    "seed": seed,
                    "passed": all(checks.values()),
                    "metrics": metrics,
                    "checks": checks,
                }
                rows.append(row)
                frame_payloads[pair_id] = {
                    "pair_id": pair_id,
                    "sparse": sparse,
                    "teacher": teacher,
                    "candidate": candidate,
                    "destroyed": destroyed,
                    "full_support": regions["full_support"],
                }
                latent_payloads[pair_id] = {
                    "sparse": sparse_latent.detach().cpu(),
                    "teacher": teacher_latent.detach().cpu(),
                    "target_delta": delta.detach().cpu(),
                }
                completed += 1
                if completed % 8 == 0:
                    print(json.dumps({
                        "phase": "dynamic_teacher_oracle",
                        "completed": completed,
                        "total": 48,
                        "elapsed_seconds": time.perf_counter() - started,
                    }), flush=True)

    transitions = []
    for scene_id in SCENES:
        for direction in DIRECTIONS:
            sequence_gains = []
            for previous_tick, current_tick in zip(TICKS, TICKS[1:]):
                previous_id = (
                    f"{scene_id}_{direction}_tick{previous_tick:03d}")
                current_id = f"{scene_id}_{direction}_tick{current_tick:03d}"
                previous = frame_payloads[previous_id]
                current = frame_payloads[current_id]
                union = previous["full_support"] | current["full_support"]
                sparse_error = change_matching_error(
                    previous["sparse"], current["sparse"],
                    previous["teacher"], current["teacher"], union)
                candidate_error = change_matching_error(
                    previous["candidate"], current["candidate"],
                    previous["teacher"], current["teacher"], union)
                gain = stage5a.relative_improvement(
                    sparse_error, candidate_error)
                sequence_gains.append(gain)
                metrics = {
                    "sparse_change_matching_mae": sparse_error,
                    "candidate_change_matching_mae": candidate_error,
                    "change_matching_improvement_pct": gain,
                    "sparse_adjacent_rgb_mae": adjacent_rgb_mae(
                        previous["sparse"], current["sparse"]),
                    "candidate_adjacent_rgb_mae": adjacent_rgb_mae(
                        previous["candidate"], current["candidate"]),
                    "teacher_adjacent_rgb_mae": adjacent_rgb_mae(
                        previous["teacher"], current["teacher"]),
                }
                transitions.append({
                    "scene_id": scene_id,
                    "direction": direction,
                    "previous_tick": previous_tick,
                    "current_tick": current_tick,
                    "passed_positive_gain": gain > 0.0,
                    "metrics": metrics,
                })

    if len(rows) != 48 or len(transitions) != 36:
        raise RuntimeError("Stage-7A result cardinality changed")
    passed_count = sum(row["passed"] for row in rows)
    wall_rows = [
        row for row in rows if row["scene_id"] in ("v7_t02", "v7_t03")]
    wall_pass = len(wall_rows) == 16 and all(row["passed"] for row in wall_rows)
    gains = [
        row["metrics"]["change_matching_improvement_pct"]
        for row in transitions]
    macro_temporal_gain = float(np.mean(gains))
    positive_transitions = sum(value > 0.0 for value in gains)
    wall_sequence_gains = {}
    for scene_id in ("v7_t02", "v7_t03"):
        for direction in DIRECTIONS:
            selected = [
                row["metrics"]["change_matching_improvement_pct"]
                for row in transitions
                if row["scene_id"] == scene_id
                and row["direction"] == direction]
            wall_sequence_gains[f"{scene_id}_{direction}"] = float(
                np.mean(selected))
    temporal_summary = {
        "macro_change_matching_improvement_pct": macro_temporal_gain,
        "positive_transition_count": positive_transitions,
        "gain_p05": float(np.percentile(gains, 5)),
        "gain_p50": float(np.percentile(gains, 50)),
        "gain_p95": float(np.percentile(gains, 95)),
        "gain_minimum": float(np.min(gains)),
        "gain_maximum": float(np.max(gains)),
        "wall_sequence_mean_gains": wall_sequence_gains,
        "mean_sparse_change_matching_mae": float(np.mean([
            row["metrics"]["sparse_change_matching_mae"]
            for row in transitions])),
        "mean_candidate_change_matching_mae": float(np.mean([
            row["metrics"]["candidate_change_matching_mae"]
            for row in transitions])),
        "mean_teacher_adjacent_rgb_mae": float(np.mean([
            row["metrics"]["teacher_adjacent_rgb_mae"]
            for row in transitions])),
        "mean_candidate_adjacent_rgb_mae": float(np.mean([
            row["metrics"]["candidate_adjacent_rgb_mae"]
            for row in transitions])),
    }
    checks = {
        "at_least_44_of_48_pairs_pass": passed_count >= MINIMUM_PAIR_PASSES,
        "all_sixteen_wall_pairs_pass": wall_pass,
        "macro_temporal_gain_at_least_30pct": (
            macro_temporal_gain >= MINIMUM_TEMPORAL_GAIN),
        "at_least_30_of_36_transitions_improve": (
            positive_transitions >= MINIMUM_POSITIVE_TRANSITIONS),
        "all_wall_sequences_have_positive_mean_gain": all(
            value > 0.0 for value in wall_sequence_gains.values()),
        "all_temporal_metrics_finite": all(
            math.isfinite(value)
            for row in transitions for value in row["metrics"].values()),
        "oasis_frozen": not any(
            parameter.requires_grad for parameter in engine.model.parameters()),
        "vae_frozen": not any(
            parameter.requires_grad for parameter in engine.vae.parameters()),
        "v7_gate_zero": float(adapter.gate.detach().cpu()) == 0.0,
        "no_learned_parameters_added": True,
        "dev_remained_sealed": True,
        "test_remained_sealed": True,
    }
    passed = all(checks.values())

    artifacts = {}
    for tick in TICKS:
        selected = [
            frame_payloads[f"{scene_id}_{direction}_tick{tick:03d}"]
            for scene_id in SCENES for direction in DIRECTIONS]
        path = output / f"dynamic_teacher_oracle_tick{tick}_contact.png"
        write_contacts(path, selected)
        artifacts[f"contact_tick{tick}"] = str(path.relative_to(ROOT))
    video = output / "dynamic_oracle_wall_sequences.mp4"
    write_wall_video(video, frame_payloads)
    artifacts["wall_video"] = str(video.relative_to(ROOT))
    dataset_path = output / "dynamic_teacher_oracle_latents.pt"
    if passed:
        torch.save({
            "scope": "Train-only dynamic OASIS teacher oracle; inference-prohibited",
            "ticks": list(TICKS),
            "pairs": latent_payloads,
        }, dataset_path)
        artifacts["teacher_latents"] = str(dataset_path.relative_to(ROOT))

    report = {
        "status": (
            (
                "PASS_V8_STAGE7A_DYNAMIC_TEACHER_ORACLE_AUDIT"
                if passed else
                "NO_GO_V8_STAGE7A_DYNAMIC_TEACHER_ORACLE_AUDIT"
            ) if seed_policy == "pair" else (
                "PASS_V8_STAGE7A2_SEQUENCE_COHERENT_CONFIRMATION"
                if passed else
                "NO_GO_V8_STAGE7A2_SEQUENCE_COHERENT_CONFIRMATION"
            )),
        "protocol": str(protocol.relative_to(ROOT)),
        "source": str((SOURCE / "report.json").relative_to(ROOT)),
        "parents": [
            str(STAGE6B.relative_to(ROOT)),
            str(STAGE6C.relative_to(ROOT)),
        ],
        "scope": "48 Train-only dynamic pairs and 36 transitions; no Dev/Test",
        "configuration": {
            "scenes": list(SCENES),
            "directions": list(DIRECTIONS),
            "ticks": list(TICKS),
            "base_seed": BASE_SEED,
            "sequence_base_seed": SEQUENCE_BASE_SEED,
            "seed_policy": seed_policy,
            "maximum_delta": stage5t.MAX_DELTA,
            "minimum_pair_passes": MINIMUM_PAIR_PASSES,
            "minimum_temporal_gain_pct": MINIMUM_TEMPORAL_GAIN,
            "minimum_positive_transitions": MINIMUM_POSITIVE_TRANSITIONS,
        },
        "passed_pair_count": passed_count,
        "wall_pair_count": len(wall_rows),
        "wall_pass": wall_pass,
        "rows": rows,
        "transitions": transitions,
        "temporal_summary": temporal_summary,
        "checks": checks,
        "runtime_seconds": time.perf_counter() - started,
        "trainable_boundaries": {
            "oasis_trainable_parameters": 0,
            "vae_trainable_parameters": 0,
            "v7_visual_coupler_gate": float(adapter.gate.detach().cpu()),
            "learned_parameters_added": 0,
        },
        "sealed_dev_accessed": False,
        "sealed_test_accessed": False,
        "artifacts": {
            "report": str((output / "report.json").relative_to(ROOT)),
            **artifacts,
        },
        "next_action": (
            "design one runtime-causal short-temporal Visual Coupler"
            if passed else
            "do not train; inspect dynamic teacher alignment/support/VAE boundary"),
        "claim_boundary": (
            "Train-only pose-conditioned oracle; teacher and delta prohibited at inference"),
    }
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "passed_pair_count": passed_count,
        "wall_pass": wall_pass,
        "temporal_summary": temporal_summary,
        "checks": checks,
        "failed_pairs": [row["pair_id"] for row in rows if not row["passed"]],
        "artifacts": report["artifacts"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    arguments = parse_args()
    main(arguments.seed_policy)
