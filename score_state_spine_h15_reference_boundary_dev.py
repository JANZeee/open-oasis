#!/usr/bin/env python3
"""CPU-only scoring half of the H15 Dev R/E boundary-residual experiment.

This program may open Dev-E RGB *only after* it verifies that the separate
MPS generation process wrote a complete H15 generation manifest declaring no
Dev-E RGB/latent access.  It does not instantiate OASIS, VAE, or a Visual
Coupler.  The scoring mask is State-Spine projection-defined geometry, not an
independent semantic segmentation; that limitation is retained in all labels.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

import run_state_spine_h15_reference_boundary_dev as h15
from run_state_spine_p13h0_voxel_visibility_audit import cube_mask


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = h15.DEFAULT_OUTPUT
PROTOCOL = h15.PROTOCOL
FRAME_SHAPE = h15.FRAME_SHAPE
CONDITIONS = h15.CONDITIONS
VERSIONS = h15.VERSIONS
OUTSIDE_LIMIT = 1.0 / 255.0
ROI_NONINFERIORITY = 0.02
INNER_V1_NONINFERIORITY = 0.02
OUTER_NONINFERIORITY = 0.02
V2_INNER_IMPROVEMENT = 0.05
MIN_QUERY_DIRECTION_FRACTION = 0.75


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict[str, Any]) -> None:
    def _json_default(item: Any) -> Any:
        """Keep artifact-path provenance machine-readable in the final score report."""
        if isinstance(item, Path):
            return str(item)
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, torch.Tensor):
            return item.detach().cpu().tolist()
        raise TypeError(f"unsupported JSON value: {type(item).__name__}")

    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, default=_json_default) + "\n",
        encoding="utf-8")
    temporary.replace(path)


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        frame = np.asarray(image.convert("RGB"), dtype=np.uint8)
    if frame.shape != FRAME_SHAPE:
        raise RuntimeError(f"unexpected H15 scoring RGB shape {frame.shape}: {path}")
    return frame


def _root_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _masked_mean(values: np.ndarray, mask: np.ndarray) -> float | None:
    return float(values[mask].mean()) if bool(mask.any()) else None


def _masked_p95(values: np.ndarray, mask: np.ndarray) -> float | None:
    return float(np.quantile(values[mask], 0.95)) if bool(mask.any()) else None


def ring_masks(rgb_mask: np.ndarray) -> dict[str, np.ndarray]:
    """Fixed projection-defined 5px / 16px rings for all H15 conditions."""
    if rgb_mask.shape != FRAME_SHAPE[:2] or not bool(rgb_mask.any()):
        raise RuntimeError("H15 scoring ROI is empty or shape-invalid")
    binary = torch.from_numpy(rgb_mask.astype(np.float32))[None, None]
    interior = (
        1.0 - F.max_pool2d(1.0 - binary, 11, stride=1, padding=5)
    )[0, 0].numpy() > 0.999
    dilated_5 = F.max_pool2d(binary, 11, stride=1, padding=5)[0, 0].numpy() > 0.0
    dilated_16 = F.max_pool2d(binary, 33, stride=1, padding=16)[0, 0].numpy() > 0.0
    return {
        "roi": rgb_mask,
        "interior": interior,
        "inner_0_5": rgb_mask & ~interior,
        "outer_0_5": dilated_5 & ~rgb_mask,
        "outer_5_16": dilated_16 & ~dilated_5,
        "far_outside": ~dilated_16,
    }


def frame_metrics(generated: np.ndarray, target: np.ndarray, rgb_mask: np.ndarray) -> dict[str, Any]:
    if generated.shape != FRAME_SHAPE or target.shape != FRAME_SHAPE:
        raise RuntimeError("H15 generated/target RGB shape changed")
    error = np.abs(generated.astype(np.float32) - target.astype(np.float32)) / 255.0
    rings = ring_masks(rgb_mask)
    result: dict[str, Any] = {
        "rgb_roi_mae": _masked_mean(error, rings["roi"]),
        "rgb_interior_mae": _masked_mean(error, rings["interior"]),
        "rgb_inner_0_5_mae": _masked_mean(error, rings["inner_0_5"]),
        "rgb_outer_0_5_mae": _masked_mean(error, rings["outer_0_5"]),
        "rgb_outer_5_16_mae": _masked_mean(error, rings["outer_5_16"]),
        "rgb_far_outside_mae": _masked_mean(error, rings["far_outside"]),
    }
    result |= {f"{name}_pixels": int(mask.sum()) for name, mask in rings.items()}
    return result


def paired_change_metrics(candidate: np.ndarray, baseline: np.ndarray,
                          rgb_mask: np.ndarray) -> dict[str, Any]:
    if candidate.shape != FRAME_SHAPE or baseline.shape != FRAME_SHAPE:
        raise RuntimeError("H15 paired comparison RGB shape changed")
    delta = np.abs(candidate.astype(np.float32) - baseline.astype(np.float32)) / 255.0
    rings = ring_masks(rgb_mask)
    result: dict[str, Any] = {}
    for name, mask in rings.items():
        result[f"{name}_paired_change_mae"] = _masked_mean(delta, mask)
        result[f"{name}_paired_change_p95"] = _masked_p95(delta, mask)
        result[f"{name}_affected_fraction_gt_1_over_255"] = (
            float((delta[mask] > OUTSIDE_LIMIT).mean()) if bool(mask.any()) else None)
    return result


def _support_rgb_mask(raw_tick: dict[str, Any]) -> np.ndarray:
    """Analytic one-token support visualized at RGB resolution, CPU-only."""
    mask_u8, geometry = cube_mask(raw_tick)
    if not geometry.get("visible") or geometry.get("bbox") is None:
        raise RuntimeError("H15 scoring query has no visible State-Spine aperture")
    _patch, _latent, support, _boundary = h15.downsample_masks(
        torch.from_numpy(mask_u8.astype(np.float32) / 255.0))
    return F.interpolate(
        support[None, None], size=FRAME_SHAPE[:2], mode="nearest")[0, 0].numpy() > 0.0


def _load_latent(path: Path) -> torch.Tensor:
    latent = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(latent, torch.Tensor) or tuple(latent.shape) != (1, 1, 16, 18, 32):
        raise RuntimeError(f"H15 saved latent has unexpected shape: {path}")
    return latent


def _require_manifest(output: Path) -> dict[str, Any]:
    path = output / "generation_manifest.json"
    if not path.is_file():
        raise FileNotFoundError(
            "H15 scorer requires completed generation manifest before opening Dev-E RGB: "
            f"{path}")
    manifest = read_json(path)
    required_false = (
        "evaluation_rgb_opened", "evaluation_rgb_vae_encoded",
        "evaluation_rgb_used_for_inference", "test_accessed")
    if (manifest.get("protocol") != PROTOCOL
            or manifest.get("status") != "PASS_H15_DEV_GENERATION_COMPLETE_AWAITING_CPU_SCORING"
            or any(manifest.get(key) is not False for key in required_false)
            or tuple(manifest.get("conditions", [])) != CONDITIONS
            or tuple(manifest.get("fixed_diffusion_seeds", [])) != h15.DIFFUSION_SEEDS):
        raise RuntimeError("H15 generation manifest violates the Dev-E information boundary")
    return manifest


def load_generated(output: Path, contract: dict[str, Any], specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Load only generated artifacts and raw nonvisual Dev-E metadata.

    This function intentionally does not call :func:`load_rgb` on a Dev-E
    target.  The separate scoring loop below is the first such location.
    """
    manifest = _require_manifest(output)
    expected = {
        (seed_index, int(spec["query_index"])): spec
        for seed_index in range(len(h15.DIFFUSION_SEEDS))
        for spec in specs
    }
    rows = manifest.get("rows", [])
    if len(rows) != len(expected) or int(manifest.get("generated_rows", -1)) != len(expected):
        raise RuntimeError("H15 manifest query count differs from fixed Dev contract")
    result: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for saved in rows:
        key = (int(saved.get("seed_index", -1)), int(saved.get("spec", {}).get("query_index", -1)))
        spec = expected.get(key)
        if spec is None or key in seen:
            raise RuntimeError(f"H15 manifest has an unexpected or duplicate row: {key}")
        seen.add(key)
        saved_spec = saved.get("spec", {})
        for name in ("version", "prompt_tick", "action_start_tick", "query_tick", "map_source_tick"):
            if int(saved_spec.get(name, -99999)) != int(spec[name]):
                raise RuntimeError(f"H15 saved/raw metadata mismatch at {key}: {name}")
        if not np.isclose(float(saved_spec.get("query_yaw_offset_deg", np.nan)),
                          float(spec["query_yaw_offset_deg"]), atol=1.0e-6):
            raise RuntimeError(f"H15 saved/raw yaw metadata mismatch at {key}")
        conditions = saved.get("conditions", {})
        if set(conditions) != set(CONDITIONS):
            raise RuntimeError(f"H15 incomplete condition grid at {key}")
        frames: dict[str, np.ndarray] = {}
        latents: dict[str, torch.Tensor] = {}
        for condition in CONDITIONS:
            item = conditions[condition]
            frame_path = _root_path(str(item["frame_path"]))
            latent_path = _root_path(str(item["latent_path"]))
            if not frame_path.is_file() or not latent_path.is_file():
                raise FileNotFoundError(f"H15 missing generated artifact for {key}/{condition}")
            frames[condition] = load_rgb(frame_path)
            latents[condition] = _load_latent(latent_path)
            if h15.sha256_file(frame_path) != item.get("frame_sha256"):
                raise RuntimeError(f"H15 generated RGB hash mismatch at {key}/{condition}")
            if h15.tensor_sha256(latents[condition]) != item.get("latent_sha256"):
                raise RuntimeError(f"H15 generated latent hash mismatch at {key}/{condition}")
        raw_tick = contract["evaluation_ticks"][int(spec["query_tick"])]
        rgb_u8, geometry = cube_mask(raw_tick)
        if not geometry.get("visible") or geometry.get("bbox") is None:
            raise RuntimeError(f"H15 Dev query lost State-Spine projection at {key}")
        result.append({
            "seed_index": key[0],
            "diffusion_seed": int(saved["diffusion_seed"]),
            "spec": spec,
            "saved": saved,
            "frames": frames,
            "latents": latents,
            "rgb_mask": rgb_u8.astype(bool),
            "support_rgb_mask": _support_rgb_mask(raw_tick),
        })
    if set(expected) != seen:
        raise RuntimeError("H15 manifest is missing fixed Dev queries")
    return result


def _mean(values: list[float | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    return float(np.mean(present)) if present else None


def _condition_summary(rows: list[dict[str, Any]], condition: str) -> dict[str, Any]:
    summary: dict[str, Any] = {"frames": len(rows)}
    metrics = rows[0]["metrics"][condition]
    for metric in metrics:
        if metric.endswith("_pixels"):
            continue
        summary[f"{metric}_mean"] = _mean([row["metrics"][condition][metric] for row in rows])
    return summary


def _paired_summary(rows: list[dict[str, Any]], condition: str) -> dict[str, Any]:
    summary: dict[str, Any] = {"frames": len(rows)}
    metrics = rows[0]["paired"][condition]
    for metric in metrics:
        summary[f"{metric}_mean"] = _mean([row["paired"][condition][metric] for row in rows])
    return summary


def _seed_averaged_query_direction(
        rows: list[dict[str, Any]], condition: str, metric: str,
) -> dict[str, Any]:
    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(int(row["spec"]["query_index"]), []).append(row)
    values = []
    for query_index, group in sorted(grouped.items()):
        if len(group) != len(h15.DIFFUSION_SEEDS):
            raise RuntimeError("H15 seed averaging has an incomplete query group")
        baseline = _mean([item["metrics"]["expanded_support_map_only"][metric] for item in group])
        candidate = _mean([item["metrics"][condition][metric] for item in group])
        if baseline is None or candidate is None:
            continue
        values.append({
            "query_index": query_index,
            "expanded_support_map_only": baseline,
            condition: candidate,
            "relative_reduction": float((baseline - candidate) / max(baseline, 1.0e-12)),
        })
    return {
        "queries": values,
        "improved_fraction": float(np.mean([item["relative_reduction"] > 0.0 for item in values])) if values else None,
        "mean_relative_reduction": float(np.mean([item["relative_reduction"] for item in values])) if values else None,
    }


def _contact_sheet(output: Path, rows: list[dict[str, Any]]) -> Path:
    width, height, heading = 160, 90, 22
    labels = ("Dev-E target", "Frozen", "S_map lock", "Expanded map", "H15 full", "Stale ref")
    canvas = Image.new("RGB", (width * len(labels), heading + height * len(rows)), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 4), "H15 DEV (projection-defined score): target / frozen / map / expanded / full / stale", fill="black")
    for row_index, row in enumerate(rows):
        images = (
            Image.fromarray(row["target"]),
            Image.fromarray(row["frames"]["frozen_oasis"]),
            Image.fromarray(row["frames"]["original_map_lock"]),
            Image.fromarray(row["frames"]["expanded_support_map_only"]),
            Image.fromarray(row["frames"]["full_h15_coupler"]),
            Image.fromarray(row["frames"]["stale_version_map"]),
        )
        y = heading + row_index * height
        for column, image in enumerate(images):
            canvas.paste(image.resize((width, height)), (column * width, y))
        draw.text((3, y + 3),
                  f"s{row['seed_index']} v{row['spec']['version']} q{row['spec']['query_index']}",
                  fill="white")
    path = output / "h15_reference_boundary_dev_contact.png"
    canvas.save(path)
    return path


def score(output: Path, report_name: str = "report.json") -> None:
    report_path = output / report_name
    if report_path.exists():
        raise RuntimeError(f"H15 report already exists; preserve prior result: {report_path}")
    started = time.perf_counter()
    # Phase 0: only manifest, raw state/action/geometry and generated pixels.
    # No Dev-E image has been opened at this point.
    contract = h15.assert_raw_contract()
    specs = h15.query_specs(contract)
    generated = load_generated(output, contract, specs)
    print(f"H15_SCORE_LOADED_GENERATION rows={len(generated)}", flush=True)

    # Phase 1: the *first* Dev-E RGB open in this evaluator.  It only creates
    # scoring targets after the full generated condition grid is immutable.
    scored: list[dict[str, Any]] = []
    for row in generated:
        target_path = Path(row["spec"]["evaluation_target_rgb_scoring_only"])
        target = load_rgb(target_path)
        metrics = {
            condition: frame_metrics(row["frames"][condition], target, row["rgb_mask"])
            for condition in CONDITIONS
        }
        paired = {
            condition: paired_change_metrics(
                row["frames"][condition], row["frames"]["expanded_support_map_only"],
                row["rgb_mask"])
            for condition in CONDITIONS
            if condition != "expanded_support_map_only"
        }
        # A separate zero-support neutrality condition must equal original
        # S_map lock, whereas all other Coupler controls compare to expanded
        # S_map union support.
        zero_support_vs_original = {
            "rgb_bitwise": bool(np.array_equal(
                row["frames"]["zero_support"], row["frames"]["original_map_lock"])),
            "latent_bitwise": bool(torch.equal(
                row["latents"]["zero_support"], row["latents"]["original_map_lock"])),
        }
        expanded_neutrality = {
            "zero_gate_rgb_bitwise": bool(np.array_equal(
                row["frames"]["zero_gate"], row["frames"]["expanded_support_map_only"])),
            "zero_gate_latent_bitwise": bool(torch.equal(
                row["latents"]["zero_gate"], row["latents"]["expanded_support_map_only"])),
            "active_zero_output_rgb_bitwise": bool(np.array_equal(
                row["frames"]["active_zero_output"], row["frames"]["expanded_support_map_only"])),
            "active_zero_output_latent_bitwise": bool(torch.equal(
                row["latents"]["active_zero_output"], row["latents"]["expanded_support_map_only"])),
        }
        full_delta = np.abs(
            row["frames"]["full_h15_coupler"].astype(np.float32)
            - row["frames"]["expanded_support_map_only"].astype(np.float32)) / 255.0
        support = row["support_rgb_mask"]
        active_full = {
            "full_changes_any_pixel_inside_support": bool(np.any(full_delta[support] != 0.0)),
            "full_changes_any_pixel_outside_support": bool(np.any(full_delta[~support] != 0.0)),
            "full_inside_support_change_mae": _masked_mean(full_delta, support),
            "full_outside_support_change_mae": _masked_mean(full_delta, ~support),
            "direct_reference_zero_differs_from_full_rgb": bool(not np.array_equal(
                row["frames"]["direct_reference_zero"], row["frames"]["full_h15_coupler"])),
            "stale_version_differs_from_full_rgb": bool(not np.array_equal(
                row["frames"]["stale_version_map"], row["frames"]["full_h15_coupler"])),
        }
        scored.append({
            "seed_index": row["seed_index"],
            "diffusion_seed": row["diffusion_seed"],
            "spec": row["spec"],
            "target_path_dev_e_scoring_only": h15._relative(target_path),
            "target": target,
            "frames": row["frames"],
            "latents": row["latents"],
            "rgb_mask": row["rgb_mask"],
            "metrics": metrics,
            "paired": paired,
            "neutrality": expanded_neutrality | {
                "zero_support_vs_original_map_lock": zero_support_vs_original},
            "active_full": active_full,
            "generation_conditions": row["saved"]["conditions"],
        })
        print(f"H15_SCORE_QUERY s{row['seed_index']} v{row['spec']['version']} q{row['spec']['query_index']}", flush=True)

    aggregate: dict[str, Any] = {}
    directional: dict[str, Any] = {}
    for version in VERSIONS:
        rows = [row for row in scored if int(row["spec"]["version"]) == version]
        state = {condition: _condition_summary(rows, condition) for condition in CONDITIONS}
        state["paired_vs_expanded_support_map_only"] = {
            condition: _paired_summary(rows, condition)
            for condition in CONDITIONS if condition != "expanded_support_map_only"}
        aggregate[str(version)] = state
        directional[str(version)] = {
            "full_inner_boundary": _seed_averaged_query_direction(
                rows, "full_h15_coupler", "rgb_inner_0_5_mae"),
            "full_roi": _seed_averaged_query_direction(
                rows, "full_h15_coupler", "rgb_roi_mae"),
            "direct_reference_zero_inner_boundary": _seed_averaged_query_direction(
                rows, "direct_reference_zero", "rgb_inner_0_5_mae"),
            "stale_version_inner_boundary": _seed_averaged_query_direction(
                rows, "stale_version_map", "rgb_inner_0_5_mae"),
        }

    implementation_checks = {
        "generation_manifest_declares_dev_e_rgb_unopened": True,
        "scoring_is_separate_cpu_process_contract": True,
        "test_not_accessed": True,
        "all_map_conditions_paired_baseline_match_frozen_rgb": all(
            item.get("paired_baseline_matches_frozen_rgb_bitwise") is True
            for row in scored for name, item in row["generation_conditions"].items()
            if name != "frozen_oasis"),
        "all_map_conditions_paired_baseline_match_frozen_latent": all(
            item.get("paired_baseline_matches_frozen_latent_bitwise") is True
            for row in scored for name, item in row["generation_conditions"].items()
            if name != "frozen_oasis"),
        "all_map_conditions_lock_outside_latent_bitwise": all(
            item.get("all_ddim_steps_outside_latent_bitwise") is True
            for row in scored for name, item in row["generation_conditions"].items()
            if name != "frozen_oasis"),
        "zero_gate_equals_expanded_support_map_only": all(
            row["neutrality"]["zero_gate_rgb_bitwise"]
            and row["neutrality"]["zero_gate_latent_bitwise"] for row in scored),
        "active_zero_output_equals_expanded_support_map_only": all(
            row["neutrality"]["active_zero_output_rgb_bitwise"]
            and row["neutrality"]["active_zero_output_latent_bitwise"] for row in scored),
        "zero_support_equals_original_map_lock": all(
            row["neutrality"]["zero_support_vs_original_map_lock"]["rgb_bitwise"]
            and row["neutrality"]["zero_support_vs_original_map_lock"]["latent_bitwise"]
            for row in scored),
        "full_h15_has_nonzero_inside_support_effect": all(
            row["active_full"]["full_changes_any_pixel_inside_support"] for row in scored),
    }
    visual_checks: dict[str, bool] = {}
    for version in VERSIONS:
        state = aggregate[str(version)]
        expanded = state["expanded_support_map_only"]
        full = state["full_h15_coupler"]
        paired_full = state["paired_vs_expanded_support_map_only"]["full_h15_coupler"]
        roi_relative = float((expanded["rgb_roi_mae_mean"] - full["rgb_roi_mae_mean"])
                             / max(expanded["rgb_roi_mae_mean"], 1.0e-12))
        inner_relative = float((expanded["rgb_inner_0_5_mae_mean"] - full["rgb_inner_0_5_mae_mean"])
                               / max(expanded["rgb_inner_0_5_mae_mean"], 1.0e-12))
        visual_checks[f"v{version}_roi_not_worse_than_expanded_map_by_2pct"] = (
            roi_relative >= -ROI_NONINFERIORITY)
        visual_checks[f"v{version}_outer_ring_not_worse_than_expanded_map_by_2pct"] = (
            full["rgb_outer_0_5_mae_mean"]
            <= expanded["rgb_outer_0_5_mae_mean"] * (1.0 + OUTER_NONINFERIORITY))
        visual_checks[f"v{version}_far_outside_paired_change_le_1_over_255"] = (
            paired_full["far_outside_paired_change_mae_mean"] <= OUTSIDE_LIMIT)
        if version == 1:
            visual_checks["v1_inner_boundary_not_worse_than_expanded_map_by_2pct"] = (
                inner_relative >= -INNER_V1_NONINFERIORITY)
        if version == 2:
            direction = directional[str(version)]["full_inner_boundary"]
            visual_checks["v2_inner_boundary_improves_ge_5pct_vs_expanded_map"] = (
                inner_relative >= V2_INNER_IMPROVEMENT)
            visual_checks["v2_inner_boundary_improves_at_least_3_of_4_seed_averaged_queries"] = (
                direction["improved_fraction"] is not None
                and direction["improved_fraction"] >= MIN_QUERY_DIRECTION_FRACTION)
    # State-selection evidence is intentionally modest: it says that changing
    # only reference lifecycle content had an observable effect, not that a
    # detector establishes generic object recognition.
    visual_checks["correct_and_stale_reference_outputs_differ_all_queries"] = all(
        row["active_full"]["stale_version_differs_from_full_rgb"] for row in scored)
    visual_checks["direct_reference_zero_control_reported_all_queries"] = all(
        isinstance(row["active_full"]["direct_reference_zero_differs_from_full_rgb"], bool)
        for row in scored)

    if not all(implementation_checks.values()):
        status = "INVALID_H15_REFERENCE_BOUNDARY_DEV_IMPLEMENTATION"
    elif all(visual_checks.values()):
        status = "PASS_H15_REFERENCE_CONDITIONED_BOUNDARY_DEV_GATE"
    else:
        status = "NO_GO_H15_REFERENCE_CONDITIONED_BOUNDARY_DEV_GATE"

    contact = _contact_sheet(output, scored)
    serialized_rows = []
    for row in scored:
        serialized_rows.append({
            "seed_index": row["seed_index"],
            "diffusion_seed": row["diffusion_seed"],
            "spec": row["spec"],
            "target_path_dev_e_scoring_only": row["target_path_dev_e_scoring_only"],
            "metrics": row["metrics"],
            "paired_vs_expanded_support_map_only": row["paired"],
            "neutrality": row["neutrality"],
            "active_full": row["active_full"],
            "generation_conditions": row["generation_conditions"],
        })
    report = {
        "protocol": PROTOCOL,
        "status": status,
        "scope": (
            "H15 fixed-scene, reference-conditioned, pose-indexed Dev endpoint diagnostic; "
            "not a causal rollout, off-screen memory, cross-scene result, or independent semantic segmentation."),
        "execution": {
            "generation_process": "separate MPS process",
            "scoring_process": "CPU-only process",
            "dev_e_rgb_opened_only_after_complete_generation_manifest": True,
            "dev_e_rgb_used_for_inference_or_checkpoint_selection": False,
        },
        "information_boundary": {
            "dev_r_rgb_may_be_prompt_or_reference": True,
            "dev_e_rgb_opened_here_for_scoring_only": True,
            "dev_e_rgb_vae_encoded": False,
            "score_mask": "projection-defined State-Spine analytic cube aperture; not an independent render-ID/semantic mask",
            "test_accessed": False,
        },
        "frozen_boundary": {
            "oasis_frozen": True,
            "vae_frozen": True,
            "visual_coupler_checkpoint_loaded_for_generation": True,
            "traditional_overlay_used": False,
            "clean_x0_reference_used": False,
            "generated_reference_writeback_used": False,
        },
        "fixed_parameters": {
            "ddim_steps": 10,
            "fixed_diffusion_seeds": list(h15.DIFFUSION_SEEDS),
            "coupler_activation_timesteps": [299, 99],
            "map_strength": h15.MAP_STRENGTH,
            "v2_inner_boundary_improvement_threshold": V2_INNER_IMPROVEMENT,
            "v1_inner_boundary_noninferiority_limit": INNER_V1_NONINFERIORITY,
            "roi_noninferiority_limit": ROI_NONINFERIORITY,
            "outer_ring_noninferiority_limit": OUTER_NONINFERIORITY,
            "far_outside_change_limit": OUTSIDE_LIMIT,
        },
        "implementation_checks": implementation_checks,
        "visual_checks": visual_checks,
        "aggregate_by_lifecycle_version": aggregate,
        "seed_averaged_query_direction": directional,
        "queries": serialized_rows,
        "artifacts": {
            "generation_manifest": h15._relative(output / "generation_manifest.json"),
            "contact_sheet": h15._relative(contact),
        },
        "elapsed_seconds": time.perf_counter() - started,
        "interpretation": (
            "PASS means only that, in a new fixed Dev scene and this reference-conditioned "
            "endpoint protocol, the H15 Coupler improved placed-state inner-boundary fidelity "
            "relative to expanded-support map-only while retaining fixed locality controls."),
    }
    write_json(report_path, report)
    print(json.dumps({
        "status": status,
        "implementation_checks": implementation_checks,
        "visual_checks": visual_checks,
        "output": h15._relative(output),
    }, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CPU-only H15 Dev scorer; run only after H15 generation manifest exists")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--report-name", default="report.json",
        help="Output filename inside --output; use a new name to preserve a prior report.")
    args = parser.parse_args()
    if Path(args.report_name).name != args.report_name:
        raise RuntimeError("--report-name must be a filename, not a path")
    score(args.output.expanduser().resolve(), args.report_name)


if __name__ == "__main__":
    main()
