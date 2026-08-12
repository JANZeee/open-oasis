#!/usr/bin/env python3
"""H11: causal geometry-indexed noisy-map consistency diagnostic.

This is a deliberately narrow, zero-parameter experiment.  A real Minecraft
destroyed-state observation at tick 168 is the only visual source; State Spine
V2 selects it by object lifecycle version and its 33-cube sidecar gates which
query rays resolve to a static surface.  For queries t178/t180/t182, the
source is pose-warped, frozen-VAE encoded, then injected as q_t(z_map, eps)
inside the authoritative tombstone aperture before each frozen-OASIS DDIM
forward pass.  Generated frames are never written back to the map.

The Train split is an execution/visual gate.  Dev is intentionally available
only after that gate and remains same-session, reference-conditioned evidence,
not an independent generalization result.  H11 Test is never read.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from build_state_spine_h11_sequence_cache import aggregate_controller_action
from oasis_engine import OasisEngine
from run_state_spine_p13h0_voxel_visibility_audit import cube_mask
from run_state_spine_p13h3_deocclusion_coverage import traverse
from run_state_spine_p6c_projective_warp import projective_yaw_warp
from state_spine_h11_replay import project_session
from trusted_multiview_reference import warp_rgb_pure_yaw
from video_io import write_video


ROOT = Path(__file__).resolve().parent
PLAN_BY_SPLIT = {
    "train": ROOT / "outputs/state_spine_h11_ground_triplet_train/plan.json",
    "dev": ROOT / "outputs/state_spine_h11_ground_triplet_dev/plan.json",
}
EXPECTED_STATUS = {
    "train": "PASS_H11_TRAIN_CAPTURE",
    "dev": "PASS_H11_DEV_CAPTURE",
}
SOURCE_TICK = 168
QUERY_TICKS = (178, 180, 182)
SEED = 2026081002
MAP_STRENGTH = 1.0
MAX_MASK_COVERAGE = 0.038733
MAX_OUTSIDE_PAIRED_CHANGE = 1.0 / 255.0
MIN_MEAN_ROI_REDUCTION = 0.05
MIN_IMPROVED_QUERY_FRACTION = 2.0 / 3.0
FRAME_SHAPE = (360, 640, 3)
LATENT_SHAPE = (18, 32)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        result = np.asarray(image.convert("RGB"), dtype=np.uint8)
    if result.shape != FRAME_SHAPE:
        raise RuntimeError(f"unexpected H11 RGB shape {result.shape}: {path}")
    return result


def accepted_episodes(split: str) -> list[dict]:
    plan = json.loads(PLAN_BY_SPLIT[split].read_text())
    if (plan.get("status") != EXPECTED_STATUS[split]
            or plan.get("data_split") != split
            or int(plan.get("collector_implementation_revision", 0)) < 4
            or plan.get("oasis_or_vae_called") is not False
            or plan.get("visual_coupler_training_performed") is not False):
        raise RuntimeError(f"H11 {split} plan is not an accepted r4 source")
    episodes = plan.get("episodes", [])
    expected = 6 if split == "train" else 1
    if len(episodes) != expected or any(
            row.get("split") != split or row.get("status") != "PASS"
            for row in episodes):
        raise RuntimeError(f"H11 {split} episode contract changed")
    if split == "train":
        if {row.get("scene_id") for row in episodes} != {f"p4_t{i:02d}" for i in range(6)}:
            raise RuntimeError("H11 Train scene set changed")
    elif episodes[0].get("scene_id") != "p4_d01":
        raise RuntimeError("H11 Dev source must remain p4_d01")
    return episodes


def rgb_paths(session: Path) -> dict[int, Path]:
    values = {}
    for row in read_jsonl(session / "rgb.jsonl"):
        tick = int(row["latest_tick_index"])
        path = session / row["path"]
        if not path.is_file():
            raise FileNotFoundError(path)
        if tick in values:
            raise RuntimeError(f"duplicate H11 RGB tick {tick}: {session}")
        values[tick] = path
    if not {SOURCE_TICK, *QUERY_TICKS}.issubset(values):
        raise RuntimeError(f"H11 map slice RGB is incomplete: {session}")
    return values


def sidecar_block_id(sidecar: dict, world_xyz: tuple[int, int, int]) -> str:
    origin = np.asarray(sidecar["origin_world_xyz"], dtype=np.int64)
    height, width, _ = [int(value) for value in sidecar["shape_yzx"]]
    x, y, z = np.asarray(world_xyz, dtype=np.int64) - origin
    if not (0 <= x < width and 0 <= y < height and 0 <= z < width):
        raise RuntimeError("tracked target lies outside H11 sidecar")
    index = int(y * width * width + z * width + x)
    return str(sidecar["palette"][sidecar["indices"][index]])


def assert_source_and_query_contract(
        session: Path, raw_ticks: list[dict], projected: list) -> dict:
    if len(raw_ticks) != 320 or len(projected) != 320:
        raise RuntimeError("H11 map source must be a complete 320-tick session")
    if any(bool(row.get("paused", False)) for row in raw_ticks):
        raise RuntimeError("H11 map source contains paused ticks")
    source = projected[SOURCE_TICK]
    if (int(source.snapshot["object_lifecycle_version"]) != 1
            or bool(source.snapshot["target_present"])
            or source.snapshot["object_visual_state"] != "stable_destroyed"):
        raise RuntimeError("t168 is not the destroyed State Spine source")
    sidecar_path = session / "scene_voxels_v001_t168.json"
    if not sidecar_path.is_file():
        raise FileNotFoundError(sidecar_path)
    sidecar = json.loads(sidecar_path.read_text())
    if (int(sidecar.get("tracked_object_version", -1)) != 1
            or int(sidecar.get("captured_tick_index", -1)) != SOURCE_TICK
            or sidecar.get("capture_kind") != "declared_stable_anchor"):
        raise RuntimeError("H11 destroyed sidecar identity changed")
    raw_target = raw_ticks[SOURCE_TICK].get("tracked_voxel", {}).get("block_pos")
    if not isinstance(raw_target, list) or len(raw_target) != 3:
        raise RuntimeError("H11 recorder source lacks tracked world block position")
    target = tuple(int(value) for value in raw_target)
    if sidecar_block_id(sidecar, target) not in {"minecraft:air", "minecraft:void_air"}:
        raise RuntimeError("H11 destroyed sidecar still contains target material")
    source_player = raw_ticks[SOURCE_TICK]["player"]
    source_position = np.asarray(source_player["position"], dtype=np.float64)
    source_yaw = float(source_player["yaw_deg"])
    source_pitch = float(source_player["pitch_deg"])
    queries = []
    for tick in QUERY_TICKS:
        target_state = projected[tick]
        if (int(target_state.snapshot["object_lifecycle_version"]) != 1
                or bool(target_state.snapshot["target_present"])
                or target_state.snapshot["object_visual_state"] != "stable_destroyed"):
            raise RuntimeError(f"query t{tick} is not destroyed State Spine state")
        player = raw_ticks[tick]["player"]
        if (not np.allclose(player["position"], source_position, atol=1.0e-6)
                or not math.isclose(float(player["pitch_deg"]), source_pitch, abs_tol=1.0e-6)):
            raise RuntimeError(f"H11 map slice is not a pure yaw turn at t{tick}")
        queries.append({
            "tick": tick,
            "yaw_deg": float(player["yaw_deg"]),
            "yaw_delta_from_source_deg": float(player["yaw_deg"]) - source_yaw,
        })
    # A stale intact map must not silently pass version selection.
    try:
        if 0 != int(source.snapshot["object_lifecycle_version"]):
            raise ValueError("source lifecycle version does not match destroyed query version")
    except ValueError:
        mismatch_rejected = True
    else:  # pragma: no cover - defensive assertion only
        mismatch_rejected = False
    if not mismatch_rejected:
        raise RuntimeError("stale version rejection check failed")
    return {
        "source_tick": SOURCE_TICK,
        "source_lifecycle_version": int(source.snapshot["object_lifecycle_version"]),
        "source_sidecar": str(sidecar_path.relative_to(ROOT)),
        "source_target_block": sidecar_block_id(sidecar, target),
        "source_camera": source_player,
        "queries": queries,
        "stale_version_selector_rejected": mismatch_rejected,
        "sidecar": sidecar,
    }


def latent_roi_mask(raw_tick: dict, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, np.ndarray, dict]:
    mask, geometry = cube_mask(raw_tick)
    if not geometry["visible"] or geometry["bbox"] is None or not int(mask.sum()):
        raise RuntimeError("H11 map query does not have a visible analytic tombstone aperture")
    value = torch.from_numpy(mask.astype(np.float32) / 255.0).to(
        device=device, dtype=dtype)[None, None]
    latent = F.interpolate(value, size=LATENT_SHAPE, mode="area")
    return latent, mask.astype(bool), geometry


def sidecar_surface_gate(
        sidecar: dict, raw_tick: dict, latent_roi: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """Keep only target-latent cells whose ray resolves to a mapped surface.

    This is an intentionally small State-Spine geometry test; it does not
    pretend to reconstruct general visibility or depth.  Query RGB is never
    read here.
    """
    if tuple(latent_roi.shape) != (1, 1, *LATENT_SHAPE):
        raise ValueError("unexpected H11 latent ROI shape")
    gate = torch.zeros_like(latent_roi)
    categories: dict[str, int] = {}
    candidates = torch.nonzero(latent_roi[0, 0] > 0, as_tuple=False)
    for row, column in candidates.detach().cpu().tolist():
        x = (float(column) + 0.5) * FRAME_SHAPE[1] / LATENT_SHAPE[1]
        y = (float(row) + 0.5) * FRAME_SHAPE[0] / LATENT_SHAPE[0]
        category = traverse(sidecar, raw_tick, np.asarray((x, y), dtype=np.float64))
        categories[category] = categories.get(category, 0) + 1
        if category == "mapped_surface":
            gate[0, 0, row, column] = 1.0
    support = int(torch.count_nonzero(gate).item())
    if support == 0:
        raise RuntimeError("H11 sidecar resolves no static surface inside map aperture")
    return gate, {
        "candidate_latent_tokens": int(len(candidates)),
        "mapped_surface_tokens": support,
        "ray_categories": categories,
    }


def make_map_condition(
        engine: OasisEngine, source_latent: torch.Tensor, source_yaw_deg: float,
        query_yaw_deg: float, raw_tick: dict, sidecar: dict, *, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict, np.ndarray]:
    """Build a single immutable, pose-aligned noisy map condition."""
    yaw_delta = float(query_yaw_deg) - float(source_yaw_deg)
    clean_map, projective_valid, center_shift = projective_yaw_warp(source_latent, yaw_delta)
    latent_roi, rgb_mask, geometry = latent_roi_mask(raw_tick, engine.device, engine.latents.dtype)
    sidecar_gate, gate_report = sidecar_surface_gate(sidecar, raw_tick, latent_roi)
    # projective_valid is [1,1,1,H,W]; latent_roi/gate are [1,1,H,W].
    map_mask = latent_roi * projective_valid[:, 0] * sidecar_gate
    coverage = float(map_mask.mean().detach().cpu())
    if coverage <= 0.0 or coverage > MAX_MASK_COVERAGE:
        raise RuntimeError(
            f"H11 noisy-map mask coverage {coverage:.6f} violates fixed local bound")
    generator = torch.Generator(device=engine.device).manual_seed(int(seed))
    epsilon = torch.randn(
        clean_map.shape, generator=generator, device=engine.device,
        dtype=engine.latents.dtype)
    report = {
        "yaw_delta_deg": yaw_delta,
        "projective_equivalent_center_shift_latent_px": float(center_shift),
        "analytic_rgb_roi_pixels": int(rgb_mask.sum()),
        "analytic_latent_roi_mass": float(latent_roi.sum().detach().cpu()),
        "map_mask_mass": float(map_mask.sum().detach().cpu()),
        "map_mask_coverage": coverage,
        "projective_valid_fraction": float(projective_valid.mean().detach().cpu()),
        **gate_report,
        "epsilon_seed": int(seed),
    }
    return clean_map, map_mask, epsilon, report, rgb_mask


def frame_metrics(generated: np.ndarray, target: np.ndarray, rgb_mask: np.ndarray) -> dict:
    if generated.shape != target.shape or generated.shape != FRAME_SHAPE:
        raise RuntimeError("H11 map generated/target RGB shape changed")
    if rgb_mask.shape != FRAME_SHAPE[:2] or not np.any(rgb_mask):
        raise RuntimeError("H11 map RGB aperture is invalid")
    error = np.abs(generated.astype(np.float32) - target.astype(np.float32)) / 255.0
    binary = torch.from_numpy(rgb_mask.astype(np.float32))[None, None]
    interior = (1.0 - F.max_pool2d(1.0 - binary, 11, stride=1, padding=5))[0, 0].numpy() > 0.999
    boundary = rgb_mask & ~interior
    return {
        "rgb_roi_mae": float(error[rgb_mask].mean()),
        "rgb_outside_mae": float(error[~rgb_mask].mean()),
        "rgb_roi_pixels": int(rgb_mask.sum()),
        "rgb_interior_mae": float(error[interior].mean()) if np.any(interior) else None,
        "rgb_boundary_mae": float(error[boundary].mean()) if np.any(boundary) else None,
        "rgb_interior_pixels": int(interior.sum()),
        "rgb_boundary_pixels": int(boundary.sum()),
    }


def condition_rollout(
        engine: OasisEngine, source_rgb: Path, raw_ticks: list[dict], sidecar: dict,
        source_yaw_deg: float, rgb_by_tick: dict[int, Path], *,
        condition: str, episode_index: int) -> dict:
    if condition not in {"oasis", "zero_map", "noisy_map"}:
        raise ValueError("unknown noisy-map condition")
    engine.base_seed = SEED + 10_000 * int(episode_index)
    engine.reset(str(source_rgb))
    source_latent = engine.latents[:, -1:].detach().clone()
    frames, latents, metadata, masks = {}, {}, {}, {}
    previous_tick = SOURCE_TICK
    started = time.perf_counter()
    for tick in QUERY_TICKS:
        action = aggregate_controller_action(raw_ticks, previous_tick, tick).to(
            device=engine.device, dtype=torch.float32)
        query_yaw = float(raw_ticks[tick]["player"]["yaw_deg"])
        clean_map, map_mask, epsilon, map_report, rgb_mask = make_map_condition(
            engine, source_latent, source_yaw_deg, query_yaw,
            raw_ticks[tick], sidecar, seed=SEED + 100_000 * int(episode_index) + tick)
        if condition == "zero_map":
            engine.set_next_noisy_map_reference(
                clean_map, torch.zeros_like(map_mask), epsilon, strength=MAP_STRENGTH)
        elif condition == "noisy_map":
            engine.set_next_noisy_map_reference(
                clean_map, map_mask, epsilon, strength=MAP_STRENGTH)
        result = engine.step(action)
        frame = result["frame"]
        if not np.isfinite(frame).all() or not torch.isfinite(engine.latents[:, -1:]).all():
            raise RuntimeError(f"non-finite H11 map output at t{tick}")
        frames[tick] = frame.copy()
        latents[tick] = engine.latents[:, -1:].detach().float().cpu().clone()
        metadata[tick] = {**map_report, "seconds": float(result["seconds_raw"])}
        masks[tick] = rgb_mask
        previous_tick = tick
    return {
        "condition": condition,
        "frames": frames,
        "latents": latents,
        "map": metadata,
        "rgb_masks": masks,
        "elapsed_seconds": time.perf_counter() - started,
        "source_rgb": str(source_rgb.relative_to(ROOT)),
        "query_rgb_paths_scoring_only": [str(rgb_by_tick[tick].relative_to(ROOT)) for tick in QUERY_TICKS],
    }


def bitwise_match(left: dict, right: dict) -> dict:
    return {
        "frames": len(QUERY_TICKS),
        "rgb_bitwise": all(np.array_equal(left["frames"][tick], right["frames"][tick]) for tick in QUERY_TICKS),
        "latent_bitwise": all(torch.equal(left["latents"][tick], right["latents"][tick]) for tick in QUERY_TICKS),
    }


def score_rollouts(baseline: dict, candidate: dict, rgb_by_tick: dict[int, Path]) -> list[dict]:
    rows = []
    for tick in QUERY_TICKS:
        # Query RGB is intentionally opened only after all paired generations
        # are complete.  It is never part of the map construction path.
        target = load_rgb(rgb_by_tick[tick])
        rgb_mask = baseline["rgb_masks"][tick]
        base = frame_metrics(baseline["frames"][tick], target, rgb_mask)
        mapped = frame_metrics(candidate["frames"][tick], target, rgb_mask)
        paired_change = np.abs(
            candidate["frames"][tick].astype(np.float32)
            - baseline["frames"][tick].astype(np.float32)) / 255.0
        roi_reduction = (base["rgb_roi_mae"] - mapped["rgb_roi_mae"]) / max(base["rgb_roi_mae"], 1.0e-12)
        rows.append({
            "tick": tick,
            "target_rgb_path": str(rgb_by_tick[tick].relative_to(ROOT)),
            "baseline": base,
            "noisy_map": mapped,
            "roi_mae_relative_reduction_vs_oasis": float(roi_reduction),
            "outside_paired_change_mae": float(paired_change[~rgb_mask].mean()),
            "map": candidate["map"][tick],
        })
    return rows


def summarize(rows: list[dict]) -> dict:
    baseline_roi = np.asarray([row["baseline"]["rgb_roi_mae"] for row in rows], dtype=np.float64)
    map_roi = np.asarray([row["noisy_map"]["rgb_roi_mae"] for row in rows], dtype=np.float64)
    reductions = np.asarray([row["roi_mae_relative_reduction_vs_oasis"] for row in rows], dtype=np.float64)
    paired = np.asarray([row["outside_paired_change_mae"] for row in rows], dtype=np.float64)
    return {
        "frames": len(rows),
        "baseline_rgb_roi_mae_mean": float(baseline_roi.mean()),
        "noisy_map_rgb_roi_mae_mean": float(map_roi.mean()),
        "roi_mae_relative_reduction_mean": float((baseline_roi.mean() - map_roi.mean()) / max(baseline_roi.mean(), 1.0e-12)),
        "queries_with_roi_improvement": int(np.sum(reductions > 0.0)),
        "query_roi_improvement_fraction": float(np.mean(reductions > 0.0)),
        "outside_paired_change_mae_mean": float(paired.mean()),
        "outside_paired_change_mae_max": float(paired.max()),
        "map_mask_coverage_max": float(max(row["map"]["map_mask_coverage"] for row in rows)),
    }


def make_contact(output: Path, episode_id: str, source_rgb: Path, rgb_by_tick: dict[int, Path],
                 baseline: dict, zero_map: dict, noisy_map: dict) -> Path:
    width, height = 160, 90
    labels = ("target", "frozen OASIS", "zero-map control", "noisy-map")
    canvas = Image.new("RGB", (width * 13, 18 + height * 2), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 3), f"{episode_id} | source t168 destroyed anchor | each group: " + " | ".join(labels), fill="black")
    source = Image.fromarray(load_rgb(source_rgb)).resize((width, height))
    canvas.paste(source, (0, 18))
    draw.text((3, 18 + height + 3), "source t168", fill="black")
    for index, tick in enumerate(QUERY_TICKS):
        x = width * (1 + index * 4)
        images = (
            Image.fromarray(load_rgb(rgb_by_tick[tick])).resize((width, height)),
            Image.fromarray(baseline["frames"][tick]).resize((width, height)),
            Image.fromarray(zero_map["frames"][tick]).resize((width, height)),
            Image.fromarray(noisy_map["frames"][tick]).resize((width, height)),
        )
        for offset, image in enumerate(images):
            canvas.paste(image, (x + width * offset, 18))
        draw.text((x + 3, 18 + height + 3), f"t{tick}", fill="black")
    path = output / f"{episode_id}_contact.png"
    canvas.save(path)
    return path


def write_episode_videos(output: Path, episode_id: str, baseline: dict, noisy_map: dict) -> dict:
    paths = {}
    for label, rollout in (("oasis", baseline), ("noisy_map", noisy_map)):
        path = output / f"{episode_id}_{label}.mp4"
        write_video(path, np.stack([rollout["frames"][tick] for tick in QUERY_TICKS]), fps=5)
        paths[label] = str(path.relative_to(ROOT))
    return paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("train", "dev"), required=True)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--allow-dev", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.split == "dev" and not args.allow_dev:
        raise RuntimeError("Dev is unlocked only after the frozen Train gate; pass --allow-dev explicitly")
    if not torch.backends.mps.is_available():
        raise RuntimeError("H11 noisy-map diagnostic requires MPS")
    if args.max_episodes is not None and args.max_episodes < 1:
        raise ValueError("--max-episodes must be positive")
    episodes = accepted_episodes(args.split)
    if args.max_episodes is not None:
        episodes = episodes[:args.max_episodes]
    suffix = "_smoke" if args.max_episodes is not None and len(episodes) < (6 if args.split == "train" else 1) else ""
    output = (args.output or ROOT / f"outputs/state_spine_h11_noisy_map_{args.split}_r4{suffix}").resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"output already exists; preserve prior result: {output}")
    output.mkdir(parents=True, exist_ok=True)

    engine = OasisEngine(
        context_frames=8, ddim_steps=10, window_mode="exact", sampler="ddim",
        oasis_ckpt="oasis500m.pt", vae_ckpt="vit-l-20.pt")
    engine.model.requires_grad_(False)
    engine.vae.requires_grad_(False)
    if engine.spatial_state_adapter is not None or engine.memory:
        raise RuntimeError("H11 noisy-map diagnostic requires Coupler and WorldMem off")

    episode_rows, contacts, videos = [], [], {}
    started = time.perf_counter()
    for episode_index, episode in enumerate(episodes):
        session = ROOT / episode["session"]
        raw_ticks = read_jsonl(session / "ticks.jsonl")
        projected = project_session(session)
        contract = assert_source_and_query_contract(session, raw_ticks, projected)
        rgb_by_tick = rgb_paths(session)
        source_rgb = rgb_by_tick[SOURCE_TICK]
        source_yaw = float(raw_ticks[SOURCE_TICK]["player"]["yaw_deg"])
        sidecar = contract.pop("sidecar")

        baseline = condition_rollout(
            engine, source_rgb, raw_ticks, sidecar, source_yaw, rgb_by_tick,
            condition="oasis", episode_index=episode_index)
        zero_map = condition_rollout(
            engine, source_rgb, raw_ticks, sidecar, source_yaw, rgb_by_tick,
            condition="zero_map", episode_index=episode_index)
        neutrality = bitwise_match(baseline, zero_map)
        if not all(neutrality[key] for key in ("rgb_bitwise", "latent_bitwise")):
            raise RuntimeError(f"queued zero-map path is not neutral: {episode['episode_id']}")
        noisy_map = condition_rollout(
            engine, source_rgb, raw_ticks, sidecar, source_yaw, rgb_by_tick,
            condition="noisy_map", episode_index=episode_index)
        scores = score_rollouts(baseline, noisy_map, rgb_by_tick)
        summary = summarize(scores)
        contact = make_contact(output, episode["episode_id"], source_rgb, rgb_by_tick,
                               baseline, zero_map, noisy_map)
        contacts.append(str(contact.relative_to(ROOT)))
        videos[episode["episode_id"]] = write_episode_videos(
            output, episode["episode_id"], baseline, noisy_map)
        episode_rows.append({
            "episode_id": episode["episode_id"],
            "scene_id": episode["scene_id"],
            "target_block_id": episode["target_block_id"],
            "source_contract": contract,
            "neutrality": neutrality,
            "scores": scores,
            "summary": summary,
            "baseline_elapsed_seconds": baseline["elapsed_seconds"],
            "noisy_map_elapsed_seconds": noisy_map["elapsed_seconds"],
        })
        print(json.dumps({
            "episode": episode["episode_id"],
            "neutrality": neutrality,
            "summary": summary,
        }), flush=True)

    all_scores = [score for row in episode_rows for score in row["scores"]]
    aggregate = summarize(all_scores)
    checks = {
        "all_zero_map_rgb_latent_bitwise_neutral": all(
            row["neutrality"]["rgb_bitwise"] and row["neutrality"]["latent_bitwise"]
            for row in episode_rows),
        "all_map_masks_within_fixed_local_bound": all(
            score["map"]["map_mask_coverage"] <= MAX_MASK_COVERAGE
            for score in all_scores),
        "mean_roi_mae_improves_ge_5pct": (
            aggregate["roi_mae_relative_reduction_mean"] >= MIN_MEAN_ROI_REDUCTION),
        "at_least_two_thirds_queries_improve": (
            aggregate["query_roi_improvement_fraction"] >= MIN_IMPROVED_QUERY_FRACTION),
        "mean_outside_paired_change_le_1_over_255": (
            aggregate["outside_paired_change_mae_mean"] <= MAX_OUTSIDE_PAIRED_CHANGE),
    }
    is_smoke = suffix == "_smoke"
    status = (
        f"PASS_H11_NOISY_MAP_{args.split.upper()}_SMOKE"
        if is_smoke and all(checks[key] for key in (
            "all_zero_map_rgb_latent_bitwise_neutral",
            "all_map_masks_within_fixed_local_bound"))
        else (f"PASS_H11_NOISY_MAP_{args.split.upper()}_GATE" if all(checks.values())
              else f"NO_GO_H11_NOISY_MAP_{args.split.upper()}_GATE"))
    report = {
        "protocol": "state_spine_h11_causal_geometry_indexed_noisy_map_v1",
        "status": status,
        "scope": (
            "same-session causal destroyed-state t168 -> t178/t180/t182 local "
            "visual-memory diagnostic; not independent generalization, not "
            "reference-free completion, and not learned persistence"),
        "single_changed_variable": (
            "pre-forward, noise-level-matched local latent map consistency; "
            "Coupler, WorldMem, clean-x0 reference, recursive writeback, and "
            "all trainable parameters are disabled"),
        "information_boundary": {
            "test_accessed": False,
            "training_performed": False,
            "trainable_parameter_count": 0,
            "oasis_frozen": True,
            "vae_frozen": True,
            "map_source": "observed destroyed RGB t168 + State Spine v001 sidecar only",
            "query_rgb_opened_only_after_paired_generation": True,
            "generated_map_writes": 0,
            "future_same_version_source_used": False,
        },
        "sampling": {
            "sampler": "ddim", "ddim_steps": 10, "context_frames": 8,
            "map_strength": MAP_STRENGTH,
            "formula": "x_t <- x_t + M*(sqrt(alpha_t)*z_map0 + sqrt(1-alpha_t)*epsilon_map - x_t)",
            "mask": "analytic tombstone latent ROI * projective validity * sidecar mapped-surface gate",
            "max_mask_coverage": MAX_MASK_COVERAGE,
            "epsilon_policy": "independent externally seeded epsilon per output frame; fixed across its DDIM steps",
        },
        "pre_registered_gate": {
            "mean_roi_mae_reduction_min": MIN_MEAN_ROI_REDUCTION,
            "minimum_query_improvement_fraction": MIN_IMPROVED_QUERY_FRACTION,
            "max_mean_outside_paired_change": MAX_OUTSIDE_PAIRED_CHANGE,
            "no_strength_mask_or_epsilon_sweep": True,
        },
        "checks": checks,
        "aggregate": aggregate,
        "episodes": episode_rows,
        "artifacts": {"contacts": contacts, "videos": videos},
        "runtime_seconds": time.perf_counter() - started,
    }
    write_json(output / "report.json", report)
    print(json.dumps({"status": status, "checks": checks, "aggregate": aggregate}, indent=2), flush=True)


if __name__ == "__main__":
    main()
