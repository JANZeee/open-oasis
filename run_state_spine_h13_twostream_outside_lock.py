#!/usr/bin/env python3
"""H13-A: paired two-stream DDIM outside-lock development diagnostic.

This is one deliberately narrow, zero-parameter follow-up to H12.  It keeps
the original H12 noisy-map condition *inside* its authoritative local support,
but after every DDIM transition it copies a same-noise frozen-OASIS branch
outside that support.  The goal is to test whether H12's local fidelity can
survive without the nonlocal visual changes that made map-only a formal NO-GO.

Scope and information boundary
------------------------------
* Existing H12 p4_t00 R/E pair only; this is development evidence, not Test.
* R RGB is the only visual reference input.  E RGB is opened only after all
  condition outputs have been written to disk.
* OASIS and VAE are frozen; Visual Coupler, memory, clean-x0 references and
  post-DDIM transforms are disabled.
* Every endpoint starts from the permitted R calibration prompt.  This is not
  a continuous rollout or an off-screen-memory result.

The code deliberately has no strength, mask or seed sweep.  It runs exactly
the pre-registered H12 query grid once and records a PASS/NO_GO decision.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

import run_state_spine_h12_multianchor_map_routing as h12_map
from build_state_spine_h11_sequence_cache import aggregate_controller_action
from oasis_engine import OasisEngine
from trusted_multiview_reference import _encode_rgb, warp_rgb_pure_yaw
from video_io import write_video


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "outputs/state_spine_h13_twostream_outside_lock_dev_r1"
SMOKE_OUTPUT = ROOT / "outputs/state_spine_h13_twostream_outside_lock_dev_smoke_r1"

SEED = 2026081015
MAP_STRENGTH = 1.0
MAX_MASK_COVERAGE = h12_map.MAX_MASK_COVERAGE
MAX_OUTSIDE_PAIRED_CHANGE = 1.0 / 255.0
MIN_ABSOLUTE_REDUCTION = 0.05
MIN_IMPROVED_FRACTION = 0.75
MAX_RING_DEGRADATION = 0.02
VISUAL_STATES = h12_map.VISUAL_STATES

# Fixed H12 map-only development improvements.  H13 must retain at least
# half of each, in addition to the absolute 5% requirement above.
H12_HISTORICAL_REDUCTION = {1: 0.1124499, 2: 0.3184445}


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def assert_plain_frozen_boundary(engine: OasisEngine) -> None:
    """Fail closed if anything besides the H13 noisy-map hook is active."""
    forbidden = {
        "memory": engine.memory,
        "anchor": engine.anchor,
        "state_adapter": engine.state_adapter is not None,
        "temporal_action_coupler": engine.temporal_action_coupler is not None,
        "visual_coupler": engine.spatial_state_adapter is not None,
        "clean_x0_reference_queued": engine._next_latent_reference is not None,
        "renorm_alpha": engine.renorm_alpha != 0.0,
        "lowpass_alpha": engine.lowpass_alpha != 0.0,
        "reproject_every": engine.reproject_every != 0,
        "color_anchor": engine.color_anchor != 0.0,
        "context_noise": engine.context_noise,
    }
    enabled = [name for name, value in forbidden.items() if value]
    if engine.sampler != "ddim" or engine.ddim_steps != 10 or enabled:
        raise RuntimeError(
            "H13 requires plain frozen DDIM10 OASIS; unexpected settings: "
            f"sampler={engine.sampler}, ddim={engine.ddim_steps}, enabled={enabled}")


def make_engine() -> OasisEngine:
    if not torch.backends.mps.is_available():
        raise RuntimeError("H13 requires the local MPS runtime")
    engine = OasisEngine(
        context_frames=8, ddim_steps=10, window_mode="exact", sampler="ddim",
        oasis_ckpt="oasis500m.pt", vae_ckpt="vit-l-20.pt")
    engine.model.requires_grad_(False)
    engine.vae.requires_grad_(False)
    assert_plain_frozen_boundary(engine)
    return engine


def release_completed_mps_intermediates(engine: OasisEngine) -> None:
    """Release only dead MPS temporaries between independent endpoint runs.

    Each H13 condition resets the engine and copies its final latent/frame to
    CPU before this helper is called.  Clearing allocator cache therefore
    cannot alter a DDIM trajectory; it avoids retaining six VAE/map/reset
    workspaces on the 16GB local device before scoring starts.
    """
    gc.collect()
    if engine.device.type == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()


def ring_masks(rgb_mask: np.ndarray) -> dict[str, np.ndarray]:
    """Freeze the H13 5px inner/outer and 5--16px far-ring definitions."""
    if rgb_mask.shape != h12_map.FRAME_SHAPE[:2] or not np.any(rgb_mask):
        raise RuntimeError("invalid H13 projection-defined RGB ROI")
    binary = torch.from_numpy(rgb_mask.astype(np.float32))[None, None]
    # 11x11 max pooling implements a Chebyshev-radius-5 morphology, exactly
    # matching the prior H11 inner-boundary diagnostic.
    interior = (
        1.0 - F.max_pool2d(1.0 - binary, 11, stride=1, padding=5)
    )[0, 0].numpy() > 0.999
    dilated_5 = F.max_pool2d(binary, 11, stride=1, padding=5)[0, 0].numpy() > 0.0
    dilated_16 = F.max_pool2d(binary, 33, stride=1, padding=16)[0, 0].numpy() > 0.0
    return {
        "interior": interior,
        "inner_0_5": rgb_mask & ~interior,
        "outer_0_5": dilated_5 & ~rgb_mask,
        "outer_5_16": dilated_16 & ~dilated_5,
    }


def _masked_mean(values: np.ndarray, mask: np.ndarray) -> float | None:
    return float(values[mask].mean()) if np.any(mask) else None


def _masked_p95(values: np.ndarray, mask: np.ndarray) -> float | None:
    return float(np.quantile(values[mask], 0.95)) if np.any(mask) else None


def frame_metrics(generated: np.ndarray, target: np.ndarray, rgb_mask: np.ndarray) -> dict[str, Any]:
    """Target and paired-change metrics with fixed ring definitions."""
    if generated.shape != h12_map.FRAME_SHAPE or target.shape != h12_map.FRAME_SHAPE:
        raise RuntimeError("H13 generated/target RGB shape changed")
    error = np.abs(generated.astype(np.float32) - target.astype(np.float32)) / 255.0
    rings = ring_masks(rgb_mask)
    return {
        "rgb_roi_mae": _masked_mean(error, rgb_mask),
        "rgb_outside_mae": _masked_mean(error, ~rgb_mask),
        "rgb_roi_pixels": int(rgb_mask.sum()),
        "rgb_interior_mae": _masked_mean(error, rings["interior"]),
        "rgb_inner_0_5_mae": _masked_mean(error, rings["inner_0_5"]),
        "rgb_outer_0_5_mae": _masked_mean(error, rings["outer_0_5"]),
        "rgb_outer_5_16_mae": _masked_mean(error, rings["outer_5_16"]),
        "rgb_interior_pixels": int(rings["interior"].sum()),
        "rgb_inner_0_5_pixels": int(rings["inner_0_5"].sum()),
        "rgb_outer_0_5_pixels": int(rings["outer_0_5"].sum()),
        "rgb_outer_5_16_pixels": int(rings["outer_5_16"].sum()),
    }


def paired_change_metrics(candidate: np.ndarray, baseline: np.ndarray, rgb_mask: np.ndarray) -> dict[str, Any]:
    if candidate.shape != baseline.shape or candidate.shape != h12_map.FRAME_SHAPE:
        raise RuntimeError("invalid H13 paired RGB output")
    delta = np.abs(candidate.astype(np.float32) - baseline.astype(np.float32)) / 255.0
    rings = ring_masks(rgb_mask)
    threshold = 1.0 / 255.0
    outside = ~rgb_mask
    return {
        "outside_paired_change_mae": _masked_mean(delta, outside),
        "outside_paired_change_p95": _masked_p95(delta, outside),
        "outside_affected_fraction_gt_1_over_255": float(
            (delta[outside] > threshold).mean()),
        "outer_0_5_paired_change_mae": _masked_mean(delta, rings["outer_0_5"]),
        "outer_5_16_paired_change_mae": _masked_mean(delta, rings["outer_5_16"]),
        "outer_0_5_paired_change_p95": _masked_p95(delta, rings["outer_0_5"]),
        "outer_5_16_paired_change_p95": _masked_p95(delta, rings["outer_5_16"]),
    }


def choose_anchor_at_offset(
        reference: dict[str, Any], reference_ticks: list[dict[str, Any]], *,
        version: int, yaw_offset_deg: float,
) -> tuple[int, float]:
    """Find a same-version R anchor at a known yaw without reading E RGB."""
    center_tick = int(reference["center_calibration_ticks_by_version"][str(version)])
    center_yaw = float(reference_ticks[center_tick]["player"]["yaw_deg"])
    candidates: list[tuple[float, float, int]] = []
    for raw_tick in reference["anchor_ticks_by_version"][str(version)]:
        tick = int(raw_tick)
        offset = h12_map.wrapped_yaw_delta(
            float(reference_ticks[tick]["player"]["yaw_deg"]), center_yaw)
        candidates.append((abs(offset - yaw_offset_deg), offset, tick))
    distance, selected_offset, selected_tick = min(candidates)
    if distance > 1.0e-5:
        raise RuntimeError(
            f"H13 stale control lacks matched R yaw {yaw_offset_deg}: nearest {selected_offset}")
    return selected_tick, float(selected_offset)


def make_stale_clean_map(
        engine: OasisEngine, spec: dict[str, Any], *, reference: dict[str, Any],
        reference_ticks: list[dict[str, Any]], reference_rgb: dict[int, Path],
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Replace only visual reference content with the wrong lifecycle image.

    The correct map's geometry mask, surface gate and epsilon stay unchanged.
    That keeps the stale-version control causal: it differs solely in the
    lifecycle-mismatched visual map content.
    """
    correct_version = int(spec["version"])
    stale_version = 2 if correct_version == 1 else 1
    stale_tick, stale_offset = choose_anchor_at_offset(
        reference, reference_ticks, version=stale_version,
        yaw_offset_deg=float(spec["map_source_yaw_offset_deg"]))
    stale_rgb = reference_rgb[stale_tick]
    warped_rgb, _ = warp_rgb_pure_yaw(
        h12_map.load_rgb(stale_rgb), float(spec["map_residual_yaw_deg"]))
    clean_map = _encode_rgb(engine, warped_rgb)
    if not torch.isfinite(clean_map).all():
        raise RuntimeError("H13 stale lifecycle map became non-finite")
    return clean_map, {
        "stale_reference_content_only": True,
        "correct_query_lifecycle_version": correct_version,
        "stale_reference_lifecycle_version": stale_version,
        "stale_source_tick": stale_tick,
        "stale_source_yaw_offset_deg": stale_offset,
        "stale_source_rgb_path": str(stale_rgb.relative_to(ROOT)),
        "geometry_mask_surface_gate_and_epsilon_match_correct_map": True,
    }


def _map_condition(
        engine: OasisEngine, spec: dict[str, Any], evaluation_tick: dict[str, Any], *,
        epsilon_seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray, dict[str, Any]]:
    clean_map, map_mask, epsilon, rgb_mask, report = h12_map.make_map_condition(
        engine, spec, evaluation_tick, epsilon_seed=epsilon_seed)
    if float(map_mask.mean().detach().cpu()) > MAX_MASK_COVERAGE:
        raise RuntimeError("H13 map exceeds the fixed H12 local coverage bound")
    return clean_map, map_mask, epsilon, rgb_mask, report


def generate_one(
        engine: OasisEngine, spec: dict[str, Any], evaluation_ticks: list[dict[str, Any]], *,
        condition: str, task_seed: int, reference: dict[str, Any] | None = None,
        reference_ticks: list[dict[str, Any]] | None = None,
        reference_rgb: dict[int, Path] | None = None,
) -> dict[str, Any]:
    """Generate one H13 condition without opening its E RGB target."""
    allowed = {"frozen_oasis", "zero_map", "map_only", "outside_lock", "stale_version_map"}
    if condition not in allowed:
        raise ValueError(f"unknown H13 condition: {condition}")
    engine.base_seed = int(task_seed)
    engine.reset(str(spec["prompt_rgb"]))
    assert_plain_frozen_boundary(engine)
    query_tick = int(spec["query_tick"])
    action = aggregate_controller_action(
        evaluation_ticks, int(spec["action_start_tick"]), query_tick,
    ).to(device=engine.device, dtype=torch.float32)

    # The State-Spine projected ROI exists for scoring even when the baseline
    # deliberately receives no reference/map condition.
    _latent_roi, rgb_mask, _geometry = h12_map.latent_roi_mask(
        evaluation_ticks[query_tick], engine.device, engine.latents.dtype)
    map_report: dict[str, Any] = {"reference_map_constructed": False}
    map_mask: torch.Tensor | None = None
    if condition != "frozen_oasis":
        clean_map, map_mask, epsilon, rgb_mask, map_report = _map_condition(
            engine, spec, evaluation_ticks[query_tick],
            # Retain H12's fixed external map-noise policy exactly.  The H13
            # task seed controls the shared DDIM initial noise; this distinct
            # map epsilon must match the untouched H12 map-only regression
            # control rather than introduce a second experimental variable.
            epsilon_seed=h12_map.SEED + int(spec["version"]) * 10_000 + query_tick)
        if condition == "stale_version_map":
            if reference is None or reference_ticks is None or reference_rgb is None:
                raise RuntimeError("H13 stale-version control lacks R metadata")
            clean_map, stale_report = make_stale_clean_map(
                engine, spec, reference=reference, reference_ticks=reference_ticks,
                reference_rgb=reference_rgb)
            map_report = {**map_report, **stale_report}
        if condition == "zero_map":
            engine.set_next_noisy_map_reference(
                clean_map, torch.zeros_like(map_mask), epsilon, strength=MAP_STRENGTH)
        else:
            engine.set_next_noisy_map_reference(
                clean_map, map_mask, epsilon, strength=MAP_STRENGTH,
                outside_lock=(condition == "outside_lock"))
        support = map_mask > 0
        map_report = {
            **map_report,
            "map_soft_mask_coverage": float(map_mask.mean().detach().cpu()),
            "map_soft_mask_mass": float(map_mask.sum().detach().cpu()),
            "lock_support_definition": "map_soft_mask > 0",
            "lock_support_tokens": int(torch.count_nonzero(support).item()),
            "lock_support_coverage": float(support.float().mean().detach().cpu()),
            "lock_support_within_analytic_roi": bool(torch.all(
                (~support) | (_latent_roi > 0)).item()),
        }

    started = time.perf_counter()
    result = engine.step(action)
    frame = result["frame"].copy()
    latent = engine.latents[:, -1:].detach().float().cpu().clone()
    if not np.isfinite(frame).all() or not torch.isfinite(latent).all():
        raise RuntimeError(f"H13 {condition} produced non-finite output")
    paired_baseline = None
    if condition == "outside_lock":
        baseline_frame = result.get("paired_baseline_frame")
        baseline_latent = result.get("paired_baseline_latent")
        trace = result.get("outside_lock_step_trace", [])
        if baseline_frame is None or baseline_latent is None or len(trace) != 10:
            raise RuntimeError("H13 paired DDIM branch did not return its full baseline trace")
        paired_baseline = {
            "frame": baseline_frame.copy(),
            "latent": baseline_latent.clone(),
            "trace": trace,
        }
    return {
        "frame": frame,
        "latent": latent,
        "rgb_mask": rgb_mask,
        "map": map_report,
        "action": action.detach().float().cpu().tolist(),
        "elapsed_seconds": time.perf_counter() - started,
        "engine_seconds_raw": float(result["seconds_raw"]),
        "paired_baseline": paired_baseline,
    }


def save_generation_frames(
        output: Path, generated: list[dict[str, Any]], *, smoke: bool,
) -> None:
    """Persist every world output before any E RGB target is opened."""
    directory = output / "generated_before_scoring"
    directory.mkdir(parents=True, exist_ok=True)
    for row in generated:
        prefix = f"v{row['version']}_t{row['query_tick']:03d}"
        for key in ("frozen_oasis", "zero_map", "map_only", "legacy_map_only",
                    "outside_lock", "stale_version_map"):
            Image.fromarray(row[key]["frame"]).save(directory / f"{prefix}_{key}.png")
        paired = row["outside_lock"]["paired_baseline"]
        if paired is None:  # pragma: no cover - enforced in generate_one
            raise RuntimeError("H13 outside-lock generation is missing paired baseline")
        Image.fromarray(paired["frame"]).save(directory / f"{prefix}_paired_baseline.png")
    manifest_rows = []
    for row in generated:
        prefix = f"v{row['version']}_t{row['query_tick']:03d}"
        condition_metadata = {}
        for key in ("frozen_oasis", "zero_map", "map_only", "legacy_map_only",
                    "outside_lock", "stale_version_map"):
            value = row[key]
            condition_metadata[key] = {
                name: item for name, item in value.items()
                if name not in {"frame", "latent", "rgb_mask", "paired_baseline"}
            }
            if key == "outside_lock":
                condition_metadata[key]["paired_baseline_trace"] = value[
                    "paired_baseline"]["trace"]
        manifest_rows.append({
            "version": int(row["version"]),
            "state_name": row["state_name"],
            "query_tick": int(row["query_tick"]),
            "prompt_tick": int(row["prompt_tick"]),
            "action_start_tick": int(row["action_start_tick"]),
            "query_yaw_offset_deg": float(row["query_yaw_offset_deg"]),
            "map_source_tick": int(row["map_source_tick"]),
            "map_source_yaw_offset_deg": float(row["map_source_yaw_offset_deg"]),
            "map_residual_yaw_deg": float(row["map_residual_yaw_deg"]),
            "prompt_rgb_path": str(row["prompt_rgb"].relative_to(ROOT)),
            "map_source_rgb_path": str(row["map_source_rgb"].relative_to(ROOT)),
            "map_source_sidecar_path": str(row["map_source_sidecar"].relative_to(ROOT)),
            "neutrality": row["neutrality"],
            "conditions": condition_metadata,
            "frames": {
                key: str((directory / f"{prefix}_{key}.png").relative_to(ROOT))
                for key in ("frozen_oasis", "zero_map", "map_only", "legacy_map_only",
                            "outside_lock", "stale_version_map")
            } | {
                "paired_baseline": str((directory / f"{prefix}_paired_baseline.png").relative_to(ROOT)),
            },
        })
    write_json(output / "generation_manifest.json", {
        "protocol": "state_spine_h13_twostream_outside_lock_v1",
        "smoke": bool(smoke),
        "evaluation_rgb_opened": False,
        "generated_query_count": len(generated),
        "rows": manifest_rows,
    })
    write_json(output / "generation_complete_before_scoring.json", {
        "protocol": "state_spine_h13_twostream_outside_lock_v1",
        "generated_query_count": len(generated),
        "conditions": ["frozen_oasis", "zero_map", "map_only", "legacy_map_only",
                       "outside_lock", "stale_version_map"],
        "evaluation_rgb_opened": False,
        "generated_output_directory": str(directory.relative_to(ROOT)),
        "generation_manifest": str((output / "generation_manifest.json").relative_to(ROOT)),
    })


def _condition_summary(scored: list[dict[str, Any]], key: str, version: int) -> dict[str, Any]:
    rows = [row for row in scored if int(row["version"]) == version]
    baseline = np.asarray([row["metrics"]["frozen_oasis"]["rgb_roi_mae"] for row in rows])
    values = np.asarray([row["metrics"][key]["rgb_roi_mae"] for row in rows])
    reductions = (baseline - values) / np.maximum(baseline, 1.0e-12)
    return {
        "state": "destroyed" if version == 1 else "placed",
        "frames": len(rows),
        "frozen_oasis_rgb_roi_mae_mean": float(baseline.mean()),
        f"{key}_rgb_roi_mae_mean": float(values.mean()),
        "roi_mae_relative_reduction_mean": float(
            (baseline.mean() - values.mean()) / max(baseline.mean(), 1.0e-12)),
        "queries_with_roi_improvement": int(np.sum(reductions > 0.0)),
        "query_roi_improvement_fraction": float(np.mean(reductions > 0.0)),
    }


def _paired_summary(scored: list[dict[str, Any]], key: str, version: int) -> dict[str, Any]:
    rows = [row for row in scored if int(row["version"]) == version]
    values = [row["paired"][key] for row in rows]
    numeric = (
        "outside_paired_change_mae", "outside_paired_change_p95",
        "outside_affected_fraction_gt_1_over_255", "outer_0_5_paired_change_mae",
        "outer_5_16_paired_change_mae", "outer_0_5_paired_change_p95",
        "outer_5_16_paired_change_p95",
    )
    return {name: float(np.mean([value[name] for value in values])) for name in numeric}


def make_contact(output: Path, scored: list[dict[str, Any]]) -> Path:
    width, height = 160, 90
    labels = ("E target", "R source", "frozen", "map", "H13 lock", "stale v")
    canvas = Image.new("RGB", (width * len(labels), 22 + height * len(scored)), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 4), "H13-A DEV (projection-defined ROI): target / source / frozen / map / lock / stale", fill="black")
    for index, row in enumerate(scored):
        images = (
            Image.fromarray(h12_map.load_rgb(row["_target_path"])).resize((width, height)),
            Image.fromarray(h12_map.load_rgb(row["_source_path"])).resize((width, height)),
            Image.fromarray(row["_frames"]["frozen_oasis"]).resize((width, height)),
            Image.fromarray(row["_frames"]["map_only"]).resize((width, height)),
            Image.fromarray(row["_frames"]["outside_lock"]).resize((width, height)),
            Image.fromarray(row["_frames"]["stale_version_map"]).resize((width, height)),
        )
        y = 22 + index * height
        for column, image in enumerate(images):
            canvas.paste(image, (column * width, y))
        draw.text((3, y + 3), f"v{row['version']} t{row['query_tick']}", fill="white")
    path = output / "h13_twostream_contact.png"
    canvas.save(path)
    return path


def write_videos(output: Path, scored: list[dict[str, Any]]) -> dict[str, str]:
    paths: dict[str, str] = {}
    for version in VISUAL_STATES:
        rows = [row for row in scored if int(row["version"]) == version]
        if not rows:
            continue
        for key, short_name in (
            ("frozen_oasis", "oasis"), ("map_only", "map"),
            ("outside_lock", "outside_lock"), ("stale_version_map", "stale"),
        ):
            path = output / f"h13_v{version}_{short_name}.mp4"
            write_video(path, np.stack([row["_frames"][key] for row in rows]), fps=3)
            paths[f"v{version}_{short_name}"] = str(path.relative_to(ROOT))
    return paths


def preflight() -> dict[str, Any]:
    reference, evaluation, raw_report = h12_map.h12_sources()
    (reference_session, evaluation_session, reference_ticks, evaluation_ticks,
     reference_rgb, evaluation_rgb) = h12_map.assert_raw_contract(reference, evaluation)
    specs = h12_map.query_specs(
        reference, evaluation, reference_ticks, evaluation_ticks,
        reference_rgb, reference_session)
    specs = [{**spec, "h13_query_index": index} for index, spec in enumerate(specs)]
    return {
        "protocol": "state_spine_h13_twostream_outside_lock_v1",
        "raw_data_report": str(h12_map.H12_REPORT.relative_to(ROOT)),
        "scene_contract_sha256": reference["scene_contract_sha256"],
        "reference_session": str(reference_session.relative_to(ROOT)),
        "evaluation_session": str(evaluation_session.relative_to(ROOT)),
        "queries": len(specs),
        "query_ticks": [int(spec["query_tick"]) for spec in specs],
        "evaluation_targets_registered_but_not_opened": [
            str(evaluation_rgb[int(spec["query_tick"])].relative_to(ROOT)) for spec in specs],
        "fixed_controls": [
            "frozen_oasis", "zero_map", "map_only", "outside_lock", "stale_version_map"],
        "frozen_boundary": {
            "oasis_frozen": True,
            "vae_frozen": True,
            "visual_coupler_enabled": False,
            "trainable_parameters": 0,
            "ddim_steps": 10,
            "sampler": "ddim",
            "reference_policy": "R_only_version_selected",
        },
        "checks": {
            "accepted_h12_raw_pair": raw_report["status"]
            == "PASS_H12_INDEPENDENT_REFERENCE_EVAL_DATA_PILOT",
            "test_accessed": False,
            "evaluation_rgb_not_opened_in_preflight": True,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--smoke", action="store_true",
                        help="run one fixed destroyed query for implementation invariants only")
    parser.add_argument("--skip-videos", action="store_true",
                        help="write PNG/contact/report only (used by the smoke test)")
    parser.add_argument("--generate-only", action="store_true",
                        help="end after frozen-MPS generation and write a scoring manifest")
    parser.add_argument("--query-index", type=int, default=None,
                        help="generate exactly one locked H12 query in a fresh process")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.preflight:
        print(json.dumps(preflight(), indent=2, ensure_ascii=False))
        return
    if not args.generate_only:
        raise RuntimeError(
            "H13 generation is intentionally process-isolated. Run with "
            "--generate-only, then invoke score_state_spine_h13_twostream_outside_lock.py "
            "in a separate CPU process so E RGB is never opened in the MPS generator.")
    reference, evaluation, raw_report = h12_map.h12_sources()
    (reference_session, evaluation_session, reference_ticks, evaluation_ticks,
     reference_rgb, evaluation_rgb) = h12_map.assert_raw_contract(reference, evaluation)
    specs = h12_map.query_specs(
        reference, evaluation, reference_ticks, evaluation_ticks,
        reference_rgb, reference_session)
    specs = [{**spec, "h13_query_index": index} for index, spec in enumerate(specs)]
    if args.smoke and args.query_index is not None:
        raise ValueError("H13 --smoke and --query-index are mutually exclusive")
    if args.smoke:
        specs = [next(spec for spec in specs if int(spec["version"]) == 1)]
    elif args.query_index is not None:
        if not 0 <= args.query_index < len(specs):
            raise ValueError(f"H13 query index must be in [0,{len(specs) - 1}]")
        specs = [specs[args.query_index]]
    if args.output is not None:
        output = args.output.resolve()
    elif args.smoke:
        output = SMOKE_OUTPUT.resolve()
    elif args.query_index is not None:
        spec = specs[0]
        output = (DEFAULT_OUTPUT / "shards" /
                  f"q{args.query_index:02d}_v{spec['version']}_t{spec['query_tick']}").resolve()
    else:
        output = DEFAULT_OUTPUT.resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"H13 output already exists; preserve prior artifact: {output}")
    output.mkdir(parents=True, exist_ok=True)
    engine = make_engine()
    started = time.perf_counter()

    # Phase 1.  No E RGB is opened here.  Every condition is paired by the
    # same DDIM seed, permitted R calibration prompt and E nonvisual action.
    generated: list[dict[str, Any]] = []
    for index, spec in enumerate(specs):
        task_seed = SEED + 100_000 * int(spec["h13_query_index"])
        frozen = generate_one(
            engine, spec, evaluation_ticks, condition="frozen_oasis", task_seed=task_seed)
        release_completed_mps_intermediates(engine)
        zero = generate_one(
            engine, spec, evaluation_ticks, condition="zero_map", task_seed=task_seed)
        release_completed_mps_intermediates(engine)
        map_only = generate_one(
            engine, spec, evaluation_ticks, condition="map_only", task_seed=task_seed)
        release_completed_mps_intermediates(engine)
        # The untouched H12 implementation is a regression control for the
        # new driver's map-only (outside-lock disabled) branch.
        legacy_map_only = h12_map.generate_one(
            engine, spec, evaluation_ticks, condition="noisy_map", task_seed=task_seed)
        release_completed_mps_intermediates(engine)
        outside = generate_one(
            engine, spec, evaluation_ticks, condition="outside_lock", task_seed=task_seed)
        release_completed_mps_intermediates(engine)
        stale = generate_one(
            engine, spec, evaluation_ticks, condition="stale_version_map", task_seed=task_seed,
            reference=reference, reference_ticks=reference_ticks, reference_rgb=reference_rgb)
        release_completed_mps_intermediates(engine)
        paired = outside["paired_baseline"]
        if paired is None:  # pragma: no cover - guarded in generate_one
            raise RuntimeError("H13 outside-lock paired baseline is absent")
        neutrality = {
            "zero_map_rgb_bitwise": np.array_equal(frozen["frame"], zero["frame"]),
            "zero_map_latent_bitwise": torch.equal(frozen["latent"], zero["latent"]),
            "map_only_matches_untouched_h12_rgb_bitwise": np.array_equal(
                map_only["frame"], legacy_map_only["frame"]),
            "map_only_matches_untouched_h12_latent_bitwise": torch.equal(
                map_only["latent"], legacy_map_only["latent"]),
            "twostream_baseline_rgb_bitwise": np.array_equal(frozen["frame"], paired["frame"]),
            "twostream_baseline_latent_bitwise": torch.equal(frozen["latent"], paired["latent"]),
            "all_ddim_steps_outside_latent_bitwise": all(
                bool(step["outside_latent_bitwise_equal"]) for step in paired["trace"]),
        }
        if not all(neutrality.values()):
            raise RuntimeError(
                f"H13 implementation invariant failed at v{spec['version']}/t{spec['query_tick']}: "
                f"{neutrality}")
        generated.append({
            **spec,
            "frozen_oasis": frozen,
            "zero_map": zero,
            "map_only": map_only,
            "legacy_map_only": legacy_map_only,
            "outside_lock": outside,
            "stale_version_map": stale,
            "neutrality": neutrality,
        })
        print(json.dumps({
            "phase": "generated_before_scoring", "version": spec["version"],
            "query_tick": spec["query_tick"], "neutrality": neutrality,
        }), flush=True)

    # Make the generation-before-scoring boundary observable in the artifact
    # itself before any E target image is read.
    save_generation_frames(output, generated, smoke=args.smoke)
    release_completed_mps_intermediates(engine)
    if args.generate_only:
        print(json.dumps({
            "status": "PASS_H13_A_GENERATION_COMPLETE_AWAITING_CPU_SCORING",
            "output": str(output.relative_to(ROOT)),
            "evaluation_rgb_opened": False,
        }, ensure_ascii=False))
        return
    print("H13_SCORING_BEGIN", flush=True)

    # Phase 2.  E RGB now becomes scoring-only ground truth.  It was never
    # VAE encoded, routed, used for map selection, or used to choose settings.
    scored: list[dict[str, Any]] = []
    for row in generated:
        target_path = evaluation_rgb[int(row["query_tick"])]
        target = h12_map.load_rgb(target_path)
        rgb_mask = row["frozen_oasis"]["rgb_mask"]
        metrics = {
            key: frame_metrics(row[key]["frame"], target, rgb_mask)
            for key in ("frozen_oasis", "map_only", "outside_lock", "stale_version_map")
        }
        paired = {
            "map_only": paired_change_metrics(
                row["map_only"]["frame"], row["frozen_oasis"]["frame"], rgb_mask),
            "outside_lock": paired_change_metrics(
                row["outside_lock"]["frame"], row["frozen_oasis"]["frame"], rgb_mask),
            "stale_version_map": paired_change_metrics(
                row["stale_version_map"]["frame"], row["frozen_oasis"]["frame"], rgb_mask),
        }
        reductions = {
            key: float((metrics["frozen_oasis"]["rgb_roi_mae"] - metrics[key]["rgb_roi_mae"])
                       / max(metrics["frozen_oasis"]["rgb_roi_mae"], 1.0e-12))
            for key in ("map_only", "outside_lock", "stale_version_map")
        }
        scored.append({
            **{key: value for key, value in row.items() if key not in {
                "prompt_rgb", "map_source_rgb", "map_source_sidecar",
                "frozen_oasis", "zero_map", "map_only", "legacy_map_only",
                "outside_lock", "stale_version_map",
            }},
            "prompt_rgb_path": str(row["prompt_rgb"].relative_to(ROOT)),
            "map_source_rgb_path": str(row["map_source_rgb"].relative_to(ROOT)),
            "map_source_sidecar_path": str(row["map_source_sidecar"].relative_to(ROOT)),
            "evaluation_target_rgb_path_scoring_only": str(target_path.relative_to(ROOT)),
            "metrics": metrics,
            "paired": paired,
            "roi_mae_relative_reduction_vs_frozen": reductions,
            "conditions": {
                key: {
                    name: value for name, value in row[key].items()
                    if name not in {"frame", "latent", "rgb_mask", "paired_baseline"}
                } | ({
                    "paired_baseline_trace": row[key]["paired_baseline"]["trace"],
                } if key == "outside_lock" else {})
                for key in ("frozen_oasis", "zero_map", "map_only", "legacy_map_only",
                            "outside_lock", "stale_version_map")
            },
            "_target_path": target_path,
            "_source_path": row["map_source_rgb"],
            "_frames": {key: row[key]["frame"] for key in (
                "frozen_oasis", "map_only", "outside_lock", "stale_version_map")},
        })

    aggregate: dict[str, Any] = {}
    for version in VISUAL_STATES:
        if not any(int(row["version"]) == version for row in scored):
            continue
        aggregate[str(version)] = {
            "map_only": _condition_summary(scored, "map_only", version),
            "outside_lock": _condition_summary(scored, "outside_lock", version),
            "stale_version_map": _condition_summary(scored, "stale_version_map", version),
            "map_only_paired": _paired_summary(scored, "map_only", version),
            "outside_lock_paired": _paired_summary(scored, "outside_lock", version),
            "stale_version_map_paired": _paired_summary(scored, "stale_version_map", version),
        }

    implementation_checks = {
        "zero_map_rgb_latent_bitwise_neutral_all_queries": all(
            row["neutrality"]["zero_map_rgb_bitwise"]
            and row["neutrality"]["zero_map_latent_bitwise"] for row in scored),
        "twostream_baseline_matches_standalone_frozen_all_queries": all(
            row["neutrality"]["twostream_baseline_rgb_bitwise"]
            and row["neutrality"]["twostream_baseline_latent_bitwise"] for row in scored),
        "outside_lock_disabled_map_only_matches_untouched_h12_all_queries": all(
            row["neutrality"]["map_only_matches_untouched_h12_rgb_bitwise"]
            and row["neutrality"]["map_only_matches_untouched_h12_latent_bitwise"]
            for row in scored),
        "every_ddim_step_outside_lock_latent_bitwise_all_queries": all(
            row["neutrality"]["all_ddim_steps_outside_latent_bitwise"] for row in scored),
        "all_correct_maps_within_fixed_local_bound": all(
            row["conditions"]["map_only"]["map"]["map_soft_mask_coverage"]
            <= MAX_MASK_COVERAGE for row in scored),
        "evaluation_rgb_opened_only_after_generation_complete": True,
        "test_not_accessed": True,
        "visual_coupler_disabled": True,
        "trainable_parameters_zero": True,
    }
    # Add fixed target ring means to the lifecycle summaries before evaluating
    # the H13 visual gate.
    for version_key, state in aggregate.items():
        version = int(version_key)
        rows = [row for row in scored if int(row["version"]) == version]
        for condition in ("frozen_oasis", "map_only", "outside_lock", "stale_version_map"):
            summary_key = "outside_lock" if condition == "outside_lock" else condition
            target_summary = state[summary_key]
            for metric in ("rgb_inner_0_5_mae", "rgb_outer_0_5_mae", "rgb_outer_5_16_mae"):
                target_summary[f"{metric}_mean"] = float(np.mean([
                    row["metrics"][condition][metric] for row in rows
                    if row["metrics"][condition][metric] is not None
                ]))

    visual_checks: dict[str, bool] = {}
    if not args.smoke:
        for version in VISUAL_STATES:
            state = aggregate[str(version)]
            lock = state["outside_lock"]
            map_only = state["map_only"]
            paired = state["outside_lock_paired"]
            retained = max(MIN_ABSOLUTE_REDUCTION, 0.5 * H12_HISTORICAL_REDUCTION[version])
            visual_checks[f"v{version}_outside_lock_retains_ge_fixed_reduction"] = (
                lock["roi_mae_relative_reduction_mean"] >= retained)
            visual_checks[f"v{version}_outside_lock_at_least_75pct_queries_improve"] = (
                lock["query_roi_improvement_fraction"] >= MIN_IMPROVED_FRACTION)
            visual_checks[f"v{version}_outside_lock_mean_outside_change_le_1_over_255"] = (
                paired["outside_paired_change_mae"] <= MAX_OUTSIDE_PAIRED_CHANGE)
            for ring_key in ("rgb_inner_0_5_mae", "rgb_outer_0_5_mae"):
                visual_checks[f"v{version}_{ring_key}_not_worse_than_map_by_2pct"] = (
                    lock[f"{ring_key}_mean"] <= map_only[f"{ring_key}_mean"]
                    * (1.0 + MAX_RING_DEGRADATION))

    if args.smoke:
        status = (
            "PASS_H13_A_TWOSTREAM_SMOKE"
            if all(implementation_checks.values()) else "INVALID_H13_A_TWOSTREAM_SMOKE")
    elif not all(implementation_checks.values()):
        status = "INVALID_H13_A_TWOSTREAM_IMPLEMENTATION"
    elif all(visual_checks.values()):
        status = "PASS_H13_A_TWOSTREAM_OUTSIDE_LOCK_DEV_GATE"
    else:
        status = "NO_GO_H13_A_TWOSTREAM_OUTSIDE_LOCK_DEV_GATE"

    print("H13_CONTACT_BEGIN", flush=True)
    contact = make_contact(output, scored)
    videos = {} if (args.smoke or args.skip_videos) else write_videos(output, scored)
    serialized_rows = []
    for row in scored:
        serialized_rows.append({
            key: value for key, value in row.items()
            if key not in {"_target_path", "_source_path", "_frames"}
        })
    report = {
        "protocol": "state_spine_h13_twostream_outside_lock_v1",
        "status": status,
        "scope": (
            "one-query implementation smoke" if args.smoke else
            "H12 development-only pose-indexed endpoint routing diagnostic"),
        "algorithm": {
            "candidate": "same-noise paired DDIM outside-lock after every transition",
            "map_injection": "pre-forward noise-matched q_t(clean_map, epsilon)",
            "map_mask": "H12 soft R-only State-Spine map mask",
            "lock_support": "boolean (map_mask > 0), no threshold sweep or dilation",
            "reference_writeback": False,
            "clean_x0_replacement": False,
            "recursive_generated_memory": False,
        },
        "frozen_boundary": {
            "oasis_frozen": True,
            "vae_frozen": True,
            "visual_coupler_enabled": False,
            "trainable_parameters": 0,
            "sampler": "ddim",
            "ddim_steps": 10,
            "context_frames_capacity": 8,
            "endpoint_not_continuous_rollout": True,
        },
        "information_boundary": {
            "reference_rgb_may_be_vae_encoded": True,
            "evaluation_rgb_opened_after_all_generated_outputs_written": True,
            "evaluation_rgb_used_for_reference_or_inference": False,
            "evaluation_depth_or_render_id_used": False,
            "test_accessed": False,
        },
        "raw_data": {
            "h12_raw_report": str(h12_map.H12_REPORT.relative_to(ROOT)),
            "scene_contract_sha256": reference["scene_contract_sha256"],
            "reference_session": str(reference_session.relative_to(ROOT)),
            "evaluation_session": str(evaluation_session.relative_to(ROOT)),
            "raw_data_status": raw_report["status"],
        },
        "fixed_parameters": {
            "seed_base": SEED,
            "map_strength": MAP_STRENGTH,
            "max_map_mask_coverage": MAX_MASK_COVERAGE,
            "outside_rgb_change_limit": MAX_OUTSIDE_PAIRED_CHANGE,
            "minimum_absolute_roi_reduction": MIN_ABSOLUTE_REDUCTION,
            "minimum_improved_query_fraction": MIN_IMPROVED_FRACTION,
            "ring_degradation_limit_relative": MAX_RING_DEGRADATION,
            "historical_h12_map_reduction": H12_HISTORICAL_REDUCTION,
        },
        "implementation_checks": implementation_checks,
        "visual_checks": visual_checks,
        "aggregate_by_lifecycle_version": aggregate,
        "queries": serialized_rows,
        "artifacts": {
            "generation_boundary": str((output / "generation_complete_before_scoring.json").relative_to(ROOT)),
            "contact_sheet": str(contact.relative_to(ROOT)),
            "videos": videos,
        },
        "elapsed_seconds": time.perf_counter() - started,
        "interpretation": (
            "A PASS is only fixed-scene, reference-conditioned development evidence for "
            "pose-indexed endpoint routing. It is not learned Visual Coupler efficacy, "
            "continuous rollout, off-screen recall, or cross-scene generalization."),
    }
    write_json(output / "report.json", report)
    print("H13_REPORT_WRITTEN", flush=True)
    print(json.dumps({
        "status": status,
        "implementation_checks": implementation_checks,
        "visual_checks": visual_checks,
        "output": str(output.relative_to(ROOT)),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
