#!/usr/bin/env python3
"""P6c: exact projective yaw warp from the initial canonical latent.

This changes only P6b's linear horizontal mapping.  The new mapping is the
analytic pinhole-camera homography for pure yaw, including perspective scaling
and visibility.  No training, Test access, or parameter search is performed.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from eval_turn_capacity import visual_yaw_step
from oasis_engine import OasisEngine
from run_state_spine_p6_geometry_warp import (
    FRAME_HEIGHT,
    FRAME_WIDTH,
    HORIZONTAL_FOV_DEG,
    LATENT_WIDTH,
    SEED,
    VERTICAL_FOV_DEG,
    load_target,
)
from run_state_spine_p6b_canonical_warp import (
    aggregate,
    make_contact,
    rollout_canonical,
    summarize,
)
from train_state_spine_p5_multiscene_rollout import build_samples
from video_io import read_video, write_video


ROOT = Path(__file__).resolve().parent
P6 = ROOT / "outputs/state_spine_p6_geometry_warp"
P6B = ROOT / "outputs/state_spine_p6b_canonical_warp"
OUTPUT = ROOT / "outputs/state_spine_p6c_projective_warp"


def projective_yaw_warp(
        latent: torch.Tensor,
        yaw_delta_deg: float) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Reproject canonical [1,1,C,H,W] under a pure yaw camera rotation."""
    if tuple(latent.shape[:2]) != (1, 1) or latent.ndim != 5:
        raise ValueError(f"expected [1,1,C,H,W], got {tuple(latent.shape)}")
    _, _, _, height, width = latent.shape
    ys = torch.linspace(
        -1.0, 1.0, height, device=latent.device, dtype=latent.dtype)
    xs = torch.linspace(
        -1.0, 1.0, width, device=latent.device, dtype=latent.dtype)
    y_dst, x_dst = torch.meshgrid(ys, xs, indexing="ij")

    tan_h = math.tan(math.radians(HORIZONTAL_FOV_DEG) / 2.0)
    delta = math.radians(float(yaw_delta_deg))
    sin_delta = math.sin(delta)
    cos_delta = math.cos(delta)
    ray_x = x_dst * tan_h
    source_x_camera = cos_delta * ray_x + sin_delta
    source_z_camera = -sin_delta * ray_x + cos_delta
    safe_z = torch.where(
        source_z_camera.abs() > 1e-6,
        source_z_camera,
        torch.full_like(source_z_camera, 1e-6))
    source_x = source_x_camera / (safe_z * tan_h)
    source_y = y_dst / safe_z
    valid = (
        (source_z_camera > 0.0)
        & (source_x >= -1.0) & (source_x <= 1.0)
        & (source_y >= -1.0) & (source_y <= 1.0))
    grid = torch.stack([source_x, source_y], dim=-1)[None]
    warped = F.grid_sample(
        latent[:, 0], grid, mode="bilinear",
        padding_mode="zeros", align_corners=True)[:, None]
    mask = valid.to(latent.dtype)[None, None, None]
    equivalent_center_shift = (
        math.tan(delta) / tan_h * width / 2.0
        if abs(cos_delta) > 1e-6 else math.copysign(
            float("inf"), sin_delta))
    return warped, mask, equivalent_center_shift


def real_visual_yaw(rows: list[dict]) -> float:
    frames = [load_target(rows[0]["previous_path"])]
    frames.extend(load_target(row["target_path"]) for row in rows)
    return float(sum(
        visual_yaw_step(previous, current)
        for previous, current in zip(frames, frames[1:])))


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    p6_report = json.loads((P6 / "report.json").read_text())
    p6b_report = json.loads((P6B / "report.json").read_text())
    _, episodes = build_samples()
    dev_episodes = {
        episode_id: rows for episode_id, rows in episodes.items()
        if rows[0]["split"] == "dev"}
    if len(dev_episodes) != 4:
        raise RuntimeError("expected four Dev episodes")

    torch.manual_seed(SEED)
    engine = OasisEngine(
        context_frames=8, ddim_steps=10,
        window_mode="exact", sampler="ddim")
    engine.model.requires_grad_(False)
    engine.vae.requires_grad_(False)
    started = time.perf_counter()
    metrics = {}
    traces = {}
    calibration = {}
    contacts = []
    for episode_index, (episode_id, rows) in enumerate(dev_episodes.items()):
        frames, trace = rollout_canonical(
            engine, rows, SEED + 20_000 + episode_index,
            warp_fn=projective_yaw_warp)
        metrics[episode_id] = summarize(rows, trace)
        traces[episode_id] = trace
        write_video(
            OUTPUT / f"projective_{episode_id}.mp4",
            np.stack(frames), fps=10)

        real_yaw = real_visual_yaw(rows)
        projective_yaw = metrics[episode_id][
            "terminal_visual_yaw_deg"]
        calibration[episode_id] = {
            "real_minecraft_measured_visual_yaw_deg": real_yaw,
            "projective_measured_visual_yaw_deg": projective_yaw,
            "projective_to_real_measured_motion_ratio": (
                abs(projective_yaw) / max(abs(real_yaw), 1e-12)),
        }
        baseline = read_video(
            P6 / f"baseline_{episode_id}.mp4")[0].numpy()
        canonical = read_video(
            P6B / f"canonical_{episode_id}.mp4")[0].numpy()
        real = [load_target(rows[0]["previous_path"])]
        real.extend(load_target(row["target_path"]) for row in rows)
        # The shared contact helper accepts four rows.  Use the sharper
        # canonical P6b as the direct geometry control and P6c as the candidate.
        contacts.append(make_contact(
            episode_id, real, list(baseline),
            list(canonical), frames,
            third_label="linear canonical P6b",
            fourth_label="projective canonical P6c",
            output_dir=OUTPUT))
        print({
            "evaluation": "projective",
            "episode": episode_id,
            **metrics[episode_id],
            **calibration[episode_id],
        }, flush=True)

    projective_aggregate = aggregate(metrics)
    baseline_aggregate = p6_report["aggregate"]["baseline"]
    recursive_aggregate = p6_report["aggregate"]["geometry"]
    canonical_aggregate = p6b_report["aggregate"]["canonical_p6b"]
    baseline_gain = (
        baseline_aggregate["mean_rgb_mae"]
        - projective_aggregate["mean_rgb_mae"]
    ) / baseline_aggregate["mean_rgb_mae"]
    canonical_gain = (
        canonical_aggregate["mean_rgb_mae"]
        - projective_aggregate["mean_rgb_mae"]
    ) / canonical_aggregate["mean_rgb_mae"]
    measured_motion_ratio = float(np.mean([
        row["projective_to_real_measured_motion_ratio"]
        for row in calibration.values()]))
    # Preserve the original P6 preregistered outcome.  The real-motion-normalized
    # number is explicitly post-hoc because the command-normalized optical-flow
    # threshold was not calibrated before P6.
    original_passes = {
        "rgb_mae_gain_vs_baseline_gt_5pct": baseline_gain > 0.05,
        "all_directions_correct": (
            projective_aggregate["direction_accuracy"] == 1.0),
        "command_normalized_visual_motion_ratio_ge_20pct": (
            projective_aggregate["mean_visual_to_real_yaw_ratio"]
            >= 0.20),
        "inherits_p6_zero_mask_neutrality": (
            p6_report["neutrality"]["rgb_bitwise_equal"]
            and p6_report["neutrality"]["latent_bitwise_equal"]),
    }
    status = (
        "PASS_P6C_PROJECTIVE_WARP"
        if all(original_passes.values())
        else "NO_GO_P6C_PROJECTIVE_WARP")
    report = {
        "protocol": "state_spine_p6c_projective_warp_v1",
        "status": status,
        "single_changed_variable": (
            "linear canonical horizontal warp replaced by analytic pinhole "
            "pure-yaw homography"),
        "claim_boundary": (
            "two Dev scenes, both turn directions; sealed Test not accessed"),
        "test_accessed": False,
        "training_performed": False,
        "trainable_parameter_count": 0,
        "oasis_frozen": True,
        "vae_frozen": True,
        "geometry": {
            "vertical_fov_deg": VERTICAL_FOV_DEG,
            "horizontal_fov_deg": HORIZONTAL_FOV_DEG,
            "frame_size": [FRAME_WIDTH, FRAME_HEIGHT],
            "latent_width": LATENT_WIDTH,
            "reference_strength": 1.0,
            "reference_source": "initial canonical latent",
            "mapping": "analytic pure-yaw pinhole homography",
        },
        "original_pre_registered_passes": original_passes,
        "rgb_mae_gain_vs_baseline": float(baseline_gain),
        "rgb_mae_gain_vs_linear_canonical": float(canonical_gain),
        "posthoc_motion_calibration": {
            "warning": (
                "Farneback median flow on real Minecraft also saturates after "
                "the textured objects leave view; this does not revise the "
                "pre-registered NO_GO decision"),
            "mean_projective_to_real_measured_motion_ratio": (
                measured_motion_ratio),
            "episodes": calibration,
        },
        "aggregate": {
            "baseline_p6": baseline_aggregate,
            "recursive_p6": recursive_aggregate,
            "linear_canonical_p6b": canonical_aggregate,
            "projective_p6c": projective_aggregate,
        },
        "episodes": metrics,
        "trace": traces,
        "runtime_seconds": time.perf_counter() - started,
        "artifacts": {
            "contacts": contacts,
            "videos": [
                f"projective_{episode_id}.mp4"
                for episode_id in dev_episodes],
        },
    }
    (OUTPUT / "report.json").write_text(
        json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "status": status,
        "original_pre_registered_passes": original_passes,
        "rgb_mae_gain_vs_baseline": baseline_gain,
        "rgb_mae_gain_vs_linear_canonical": canonical_gain,
        "mean_projective_to_real_measured_motion_ratio": (
            measured_motion_ratio),
        "aggregate": report["aggregate"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
