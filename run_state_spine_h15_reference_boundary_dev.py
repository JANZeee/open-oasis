#!/usr/bin/env python3
"""H15 Dev generation: reference-conditioned boundary residual, no Dev-E RGB.

This is deliberately the *generation half* of H15.  It can read Dev-R RGB
for prompts and immutable reference content, but it never opens, encodes, or
uses Dev-E RGB.  Dev-E contributes only recorder state, controller actions,
camera metadata, and the analytic State-Spine target projection.  The paired
CPU scorer in :mod:`score_state_spine_h15_reference_boundary_dev` opens Dev-E
RGB only after this script has written a complete generation manifest.

The script is inert until a H15 v7 checkpoint is explicitly supplied.  It is
an endpoint diagnostic, not a causal rollout or a claim of general object
memory.  OASIS and VAE remain frozen throughout.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import run_minecraft_pose_h15_boundary_residual_capture as h15_raw
from bridge_state_v2 import (
    FIELD_INDEX_V2, STATE_SPINE_V2_DIM, STATE_SPINE_V2_SCHEMA_VERSION,
)
from build_state_spine_h11_sequence_cache import aggregate_controller_action
from build_visual_coupler_v7_train_cache import downsample_masks, pose_features
from oasis_engine import OasisEngine
from run_state_spine_h11_noisy_map_sampler import sidecar_surface_gate
from run_state_spine_p13h0_voxel_visibility_audit import cube_mask
from run_state_spine_p6c_projective_warp import projective_yaw_warp
from spatial_state_adapter import GeometryBoundedSceneConditionedVisualCoupler
from state_spine_h11_replay import project_session
from trusted_multiview_reference import _encode_rgb, warp_rgb_pure_yaw


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "outputs/state_spine_h15_reference_boundary_dev_r1"
PROTOCOL = "state_spine_h15_reference_conditioned_boundary_dev_v1"
FRAME_SHAPE = (360, 640, 3)
LATENT_SHAPE = (18, 32)
PATCH_SHAPE = (9, 16)
VERSIONS = (0, 1, 2)
DIFFUSION_SEEDS = (2026081101, 2026081102, 2026081103)
MAP_EPSILON_SEED = 2026081151
MAP_STRENGTH = 1.0
PARAMETER_LIMIT = 1_000_000
H15_VISUAL_STATE_FIELDS = (
    "target_block_air", "target_block_grass", "target_block_dirt",
    "target_block_stone", "target_block_wood", "target_block_sand",
    "target_present", "break_progress",
    "event_block_damaged", "event_block_destroyed", "event_block_placed",
    "object_visual_intact", "object_visual_destroyed", "object_visual_placed",
    "phase_attack_transition", "phase_placement_transition",
    "placement_support_valid", "placement_slot_selected",
    "placement_inventory_available", "placement_item_matches_target",
)
H15_VISUAL_STATE_INDICES = tuple(FIELD_INDEX_V2[name] for name in H15_VISUAL_STATE_FIELDS)

CONDITIONS = (
    "frozen_oasis",
    "original_map_lock",
    "expanded_support_map_only",
    "full_h15_coupler",
    "active_zero_output",
    "zero_gate",
    "zero_support",
    "direct_reference_zero",
    "stale_version_map",
)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_sha256(value: torch.Tensor) -> str:
    return hashlib.sha256(
        value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def load_rgb(path: Path) -> np.ndarray:
    """Open only a Dev-R RGB asset.  Dev-E calls are rejected by callers."""
    with Image.open(path) as image:
        result = np.asarray(image.convert("RGB"), dtype=np.uint8)
    if result.shape != FRAME_SHAPE:
        raise RuntimeError(f"unexpected H15 RGB shape {result.shape}: {path}")
    return result


def _relative(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _episode_by_role(plan: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows = [row for row in plan.get("episodes", []) if row.get("split") == "dev"]
    result = {str(row.get("capture_role")): row for row in rows}
    if set(result) != {"reference", "evaluation"}:
        raise RuntimeError("H15 Dev plan must contain exactly one reference/evaluation pair")
    return result


def h15_sources() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Load accepted raw *metadata* without opening Dev-E RGB.

    The raw collector was allowed to perform its one-off R/E alignment audit;
    this evaluator does not repeat it.  It trusts only a passing capture report
    and registers Dev-E RGB paths for the later CPU scorer.
    """
    plan = read_json(h15_raw.PLAN_PATH)
    report = read_json(h15_raw.REPORT_PATH)
    if (plan.get("protocol") != h15_raw.PROTOCOL
            or report.get("protocol") != h15_raw.PROTOCOL
            or plan.get("status") != "PASS_H15_RAW_TRAIN_RQ_AND_DEV_RE_CAPTURE"
            or report.get("status") != "PASS_H15_RAW_TRAIN_RQ_AND_DEV_RE_CAPTURE"):
        raise RuntimeError("H15 raw R/E capture is not an accepted passing source")
    if any(report.get(key) is not False for key in (
            "oasis_or_vae_called", "visual_coupler_training_performed",
            "latent_cache_built", "h12_sessions_accessed", "test_accessed")):
        raise RuntimeError("H15 raw report crossed its frozen-model information boundary")
    pair = report.get("dev_re_raw_alignment")
    if not isinstance(pair, dict) or pair.get("pass") is not True:
        raise RuntimeError("H15 Dev R/E raw world-reset alignment did not pass")
    roles = _episode_by_role(plan)
    reference, evaluation = roles["reference"], roles["evaluation"]
    if (reference.get("status") != "PASS" or evaluation.get("status") != "PASS"
            or reference.get("scene_contract_sha256")
            != evaluation.get("scene_contract_sha256")):
        raise RuntimeError("H15 Dev R/E rows are not an accepted shared-world pair")
    return reference, evaluation, plan, report


def exact_rgb_paths(session: Path) -> dict[int, Path]:
    result: dict[int, Path] = {}
    for item in h15_raw.h11.load_jsonl(session / "rgb.jsonl"):
        tick = int(item["latest_tick_index"])
        path = session / item["path"]
        if tick in result or not path.is_file():
            raise RuntimeError(f"invalid H15 RGB index at t{tick}: {session}")
        result[tick] = path
    return result


def _anchor_sidecars(session: Path) -> dict[tuple[int, int], Path]:
    result = h15_raw.h11._anchor_paths(session)
    if not result:
        raise RuntimeError(f"H15 session has no declared anchor sidecars: {session}")
    return result


def _wrapped_yaw_delta(current: float, origin: float) -> float:
    return h15_raw.h11.wrapped_yaw_delta(float(current), float(origin))


def _expected_present(version: int) -> bool:
    if version not in VERSIONS:
        raise ValueError(f"unsupported H15 lifecycle version: {version}")
    return version != 1


def _state_name(version: int) -> str:
    return {0: "intact", 1: "destroyed", 2: "placed"}[int(version)]


def _anchors_for(row: dict[str, Any], version: int) -> list[dict[str, Any]]:
    anchors = row.get("yaw_anchor_table", {}).get(str(version))
    if not isinstance(anchors, list) or not anchors:
        raise RuntimeError(f"H15 missing v{version} anchor table for {row['capture_role']}")
    return anchors


def _choose_reference_anchor(
        reference: dict[str, Any], reference_ticks: list[dict[str, Any]], *,
        version: int, query_yaw_offset_deg: float,
) -> tuple[int, float, float]:
    """Select a same-version Dev-R source using camera metadata only."""
    center_tick = int(reference["center_calibration_ticks_by_version"][str(version)])
    center_yaw = float(reference_ticks[center_tick]["player"]["yaw_deg"])
    candidates: list[tuple[float, float, int]] = []
    for anchor in _anchors_for(reference, version):
        tick = int(anchor["tick"])
        offset = _wrapped_yaw_delta(
            float(reference_ticks[tick]["player"]["yaw_deg"]), center_yaw)
        candidates.append((abs(float(query_yaw_offset_deg) - offset), offset, tick))
    distance, source_offset, source_tick = min(candidates)
    if distance > 3.001:
        raise RuntimeError(
            f"H15 nearest Dev-R yaw residual exceeded 3 degrees: {distance:.4f}")
    return int(source_tick), float(source_offset), float(query_yaw_offset_deg - source_offset)


def _assert_state_at(
        raw_tick: dict[str, Any], projected, version: int, *, role: str, tick: int,
) -> None:
    tracked = raw_tick.get("tracked_voxel", {})
    if (int(tracked.get("object_lifecycle_version", -1)) != int(version)
            or bool(tracked.get("present")) is not _expected_present(version)):
        raise RuntimeError(f"H15 {role} v{version}/t{tick} lifecycle state mismatch")
    vector = np.asarray(projected.vector, dtype=np.float32)
    if vector.shape != (STATE_SPINE_V2_DIM,) or vector[0] != STATE_SPINE_V2_SCHEMA_VERSION:
        raise RuntimeError("H15 State Spine V2 state vector contract changed")


def assert_raw_contract() -> dict[str, Any]:
    """Build path/tick/geometry metadata without opening evaluation RGB."""
    reference, evaluation, plan, raw_report = h15_sources()
    reference_session = ROOT / reference["session"]
    evaluation_session = ROOT / evaluation["session"]
    reference_ticks = h15_raw.h11.load_jsonl(reference_session / "ticks.jsonl")
    evaluation_ticks = h15_raw.h11.load_jsonl(evaluation_session / "ticks.jsonl")
    if (len(reference_ticks) != h15_raw.MAX_TICKS
            or len(evaluation_ticks) != h15_raw.MAX_TICKS):
        raise RuntimeError("H15 raw Dev session tick count changed")
    if any(bool(item.get("paused", False)) for item in reference_ticks + evaluation_ticks):
        raise RuntimeError("H15 Dev session contains a paused tick")
    reference_rgb = exact_rgb_paths(reference_session)
    # Register only path objects.  Do not call ``load_rgb`` on this mapping.
    evaluation_rgb = exact_rgb_paths(evaluation_session)
    reference_projected = project_session(reference_session)
    evaluation_projected = project_session(evaluation_session)
    reference_sidecars = _anchor_sidecars(reference_session)
    for version in VERSIONS:
        reference_center = int(reference["center_calibration_ticks_by_version"][str(version)])
        evaluation_center = int(evaluation["center_calibration_ticks_by_version"][str(version)])
        if reference_center not in reference_rgb or evaluation_center not in evaluation_rgb:
            raise RuntimeError(f"H15 Dev v{version} calibration RGB is missing")
        _assert_state_at(reference_ticks[reference_center], reference_projected[reference_center],
                         version, role="reference", tick=reference_center)
        _assert_state_at(evaluation_ticks[evaluation_center], evaluation_projected[evaluation_center],
                         version, role="evaluation", tick=evaluation_center)
        for anchor in _anchors_for(reference, version):
            tick = int(anchor["tick"])
            if tick not in reference_rgb or (version, tick) not in reference_sidecars:
                raise RuntimeError(f"H15 Dev-R missing v{version} source RGB/sidecar at t{tick}")
            _assert_state_at(reference_ticks[tick], reference_projected[tick],
                             version, role="reference", tick=tick)
        for anchor in _anchors_for(evaluation, version):
            tick = int(anchor["tick"])
            if tick not in evaluation_rgb:
                raise RuntimeError(f"H15 Dev-E missing v{version} registered RGB at t{tick}")
            _assert_state_at(evaluation_ticks[tick], evaluation_projected[tick],
                             version, role="evaluation", tick=tick)
    return {
        "reference": reference,
        "evaluation": evaluation,
        "plan": plan,
        "raw_report": raw_report,
        "reference_session": reference_session,
        "evaluation_session": evaluation_session,
        "reference_ticks": reference_ticks,
        "evaluation_ticks": evaluation_ticks,
        "reference_rgb": reference_rgb,
        "evaluation_rgb": evaluation_rgb,
        "reference_projected": reference_projected,
        "evaluation_projected": evaluation_projected,
        "reference_sidecars": reference_sidecars,
    }


def _analytic_masks(raw_tick: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray, dict[str, Any]]:
    """Use only State-Spine camera/voxel geometry, never RGB differences."""
    rgb_u8, geometry = cube_mask(raw_tick)
    if (not geometry.get("visible") or geometry.get("bbox") is None
            or int((rgb_u8 > 0).sum()) == 0):
        raise RuntimeError("H15 query lacks a visible analytic State-Spine aperture")
    rgb_mask = rgb_u8.astype(bool)
    patch, latent, support, _boundary = downsample_masks(
        torch.from_numpy(rgb_u8.astype(np.float32) / 255.0))
    if tuple(patch.shape) != PATCH_SHAPE or tuple(latent.shape) != LATENT_SHAPE:
        raise RuntimeError("H15 patch/latent analytic mask geometry changed")
    return patch, latent, support, rgb_mask, geometry


def query_specs(contract: dict[str, Any]) -> list[dict[str, Any]]:
    """Create H15 Dev endpoint specs without opening a Dev-E image."""
    reference = contract["reference"]
    evaluation = contract["evaluation"]
    reference_ticks = contract["reference_ticks"]
    evaluation_ticks = contract["evaluation_ticks"]
    reference_projected = contract["reference_projected"]
    evaluation_projected = contract["evaluation_projected"]
    reference_rgb = contract["reference_rgb"]
    evaluation_rgb = contract["evaluation_rgb"]
    sidecars = contract["reference_sidecars"]
    specs: list[dict[str, Any]] = []
    for version in VERSIONS:
        ref_center_tick = int(reference["center_calibration_ticks_by_version"][str(version)])
        eval_center_tick = int(evaluation["center_calibration_ticks_by_version"][str(version)])
        ref_center = reference_ticks[ref_center_tick]["player"]
        eval_center = evaluation_ticks[eval_center_tick]["player"]
        if (not np.allclose(ref_center["eye_position"], eval_center["eye_position"], atol=1.0e-6)
                or not math.isclose(float(ref_center["pitch_deg"]),
                                    float(eval_center["pitch_deg"]), abs_tol=1.0e-6)):
            raise RuntimeError(f"H15 R/E central pose differs for v{version}")
        for query_anchor in _anchors_for(evaluation, version):
            query_tick = int(query_anchor["tick"])
            query = evaluation_ticks[query_tick]["player"]
            if (not np.allclose(query["eye_position"], eval_center["eye_position"], atol=1.0e-6)
                    or not math.isclose(float(query["pitch_deg"]),
                                        float(eval_center["pitch_deg"]), abs_tol=1.0e-6)):
                raise RuntimeError(f"H15 Dev-E v{version}/t{query_tick} is not pure yaw")
            # Stable-view endpoint actions must not include an interaction.
            if any(bool(evaluation_ticks[tick]["input_state"]["attack"])
                   or bool(evaluation_ticks[tick]["input_state"]["use"])
                   for tick in range(eval_center_tick + 1, query_tick + 1)):
                raise RuntimeError("H15 stable endpoint interval contains an interaction")
            query_offset = _wrapped_yaw_delta(
                float(query["yaw_deg"]), float(eval_center["yaw_deg"]))
            source_tick, source_offset, residual = _choose_reference_anchor(
                reference, reference_ticks, version=version,
                query_yaw_offset_deg=query_offset)
            source = reference_ticks[source_tick]["player"]
            if (not np.allclose(source["eye_position"], ref_center["eye_position"], atol=1.0e-6)
                    or not math.isclose(float(source["pitch_deg"]),
                                        float(ref_center["pitch_deg"]), abs_tol=1.0e-6)):
                raise RuntimeError(f"H15 Dev-R v{version}/t{source_tick} is not pure yaw")
            source_mask, source_geometry = cube_mask(reference_ticks[source_tick])
            _patch, _latent, _support, _rgb_mask, geometry = _analytic_masks(
                evaluation_ticks[query_tick])
            if not source_geometry.get("visible") or source_geometry.get("bbox") is None:
                raise RuntimeError("H15 Dev-R source lacks visible analytic target aperture")
            pose = pose_features(
                evaluation_ticks[query_tick], reference_ticks[source_tick],
                list(geometry["bbox"]), list(source_geometry["bbox"]))
            state = np.asarray(evaluation_projected[query_tick].vector, dtype=np.float32)
            if state.shape != (STATE_SPINE_V2_DIM,) or state[0] != STATE_SPINE_V2_SCHEMA_VERSION:
                raise RuntimeError("H15 query state is not State Spine V2")
            sidecar = sidecars.get((version, source_tick))
            if sidecar is None:
                raise RuntimeError("H15 version-selected Dev-R source lacks a voxel sidecar")
            payload = read_json(sidecar)
            if int(payload.get("tracked_object_version", -1)) != version:
                raise RuntimeError("H15 selected a stale State-Spine source sidecar")
            specs.append({
                "query_index": len(specs),
                "version": int(version),
                "state_name": _state_name(version),
                "prompt_tick": ref_center_tick,
                "prompt_rgb": reference_rgb[ref_center_tick],
                "action_start_tick": eval_center_tick,
                "query_tick": query_tick,
                "query_yaw_offset_deg": float(query_offset),
                "evaluation_target_rgb_scoring_only": evaluation_rgb[query_tick],
                "map_source_tick": source_tick,
                "map_source_yaw_offset_deg": float(source_offset),
                "map_residual_yaw_deg": float(residual),
                "map_source_rgb": reference_rgb[source_tick],
                "map_source_sidecar": sidecar,
                "state72": state,
                "pose6": pose.numpy().astype(np.float32),
                "source_yaw_deg": float(source["yaw_deg"]),
                "query_yaw_deg": float(query["yaw_deg"]),
            })
    if len(specs) != len(VERSIONS) * 4:
        raise RuntimeError(f"H15 must have exactly 12 Dev queries, got {len(specs)}")
    return specs


def _stale_source_spec(spec: dict[str, Any], contract: dict[str, Any]) -> dict[str, Any]:
    """Replace only versioned visual content, never query state/geometry/mask."""
    version = int(spec["version"])
    stale_version = 1 if version in {0, 2} else 2
    source_tick, source_offset, residual = _choose_reference_anchor(
        contract["reference"], contract["reference_ticks"], version=stale_version,
        query_yaw_offset_deg=float(spec["query_yaw_offset_deg"]))
    sidecar = contract["reference_sidecars"].get((stale_version, source_tick))
    if sidecar is None:
        raise RuntimeError("H15 stale-version control lacks the selected Dev-R sidecar")
    return {
        "source_version": stale_version,
        "source_tick": source_tick,
        "source_yaw_offset_deg": source_offset,
        "residual_yaw_deg": residual,
        "source_rgb": contract["reference_rgb"][source_tick],
        "source_sidecar": sidecar,
    }


def make_engine(*, checkpoint: Path | None) -> OasisEngine:
    if not torch.backends.mps.is_available():
        raise RuntimeError("H15 Dev generation requires the local MPS runtime")
    engine = OasisEngine(
        context_frames=8, ddim_steps=10, window_mode="exact", sampler="ddim",
        oasis_ckpt="oasis500m.pt", vae_ckpt="vit-l-20.pt")
    engine.model.requires_grad_(False).eval()
    engine.vae.requires_grad_(False).eval()
    if checkpoint is not None:
        adapter = engine.install_spatial_state_adapter(
            checkpoint, state_schema_version=STATE_SPINE_V2_SCHEMA_VERSION)
        if not isinstance(adapter, GeometryBoundedSceneConditionedVisualCoupler):
            raise RuntimeError("H15 Dev requires a geometry-bounded v7 Visual Coupler checkpoint")
        parameters = sum(parameter.numel() for parameter in adapter.parameters())
        if parameters >= PARAMETER_LIMIT:
            raise RuntimeError(f"H15 Visual Coupler exceeds <1M parameter limit: {parameters}")
        if (adapter.state_dim != STATE_SPINE_V2_DIM
                or engine.spatial_state_schema_version != STATE_SPINE_V2_SCHEMA_VERSION
                or adapter.pose_dim != 6
                or tuple(adapter.state_feature_indices) != H15_VISUAL_STATE_INDICES):
            raise RuntimeError("H15 checkpoint violates the State Spine V2 / pose6 contract")
    if any(parameter.requires_grad for parameter in engine.model.parameters()):
        raise RuntimeError("H15 OASIS freeze audit failed")
    if any(parameter.requires_grad for parameter in engine.vae.parameters()):
        raise RuntimeError("H15 VAE freeze audit failed")
    return engine


def release_engine(engine: OasisEngine | None) -> None:
    if engine is not None:
        del engine
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
        torch.mps.empty_cache()


def _target_and_support_for(engine: OasisEngine, query_raw: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray, dict[str, Any]]:
    patch, latent, support, rgb_mask, geometry = _analytic_masks(query_raw)
    return (
        patch.to(engine.device, dtype=engine.latents.dtype),
        latent.to(engine.device, dtype=engine.latents.dtype),
        support.to(engine.device, dtype=engine.latents.dtype),
        rgb_mask,
        geometry,
    )


def make_reference_map(
        engine: OasisEngine, spec: dict[str, Any], contract: dict[str, Any], *,
        epsilon_seed: int, stale: bool = False,
) -> dict[str, Any]:
    """Build a frozen-VAE map/reference from Dev-R RGB only.

    `stale=True` changes only the lifecycle-selected reference content.  Query
    State Spine state, query projection, support, map epsilon and all other
    geometry are left untouched by the caller.
    """
    query_raw = contract["evaluation_ticks"][int(spec["query_tick"])]
    patch, latent_roi, support, rgb_mask, geometry = _target_and_support_for(engine, query_raw)
    if stale:
        source = _stale_source_spec(spec, contract)
    else:
        source = {
            "source_version": int(spec["version"]),
            "source_tick": int(spec["map_source_tick"]),
            "source_yaw_offset_deg": float(spec["map_source_yaw_offset_deg"]),
            "residual_yaw_deg": float(spec["map_residual_yaw_deg"]),
            "source_rgb": Path(spec["map_source_rgb"]),
            "source_sidecar": Path(spec["map_source_sidecar"]),
        }
    # This is the only RGB opening in generation.  `source_rgb` is always a
    # Dev-R path asserted by the raw contract; Dev-E RGB remains registered
    # but unopened until the separate scorer.
    source_rgb = load_rgb(Path(source["source_rgb"]))
    warped_rgb, projective_valid_rgb = warp_rgb_pure_yaw(
        source_rgb, float(source["residual_yaw_deg"]))
    clean_map = _encode_rgb(engine, warped_rgb)
    source_latent = _encode_rgb(engine, source_rgb)
    _warped_latent, projective_valid_latent, center_shift = projective_yaw_warp(
        source_latent, float(source["residual_yaw_deg"]))
    sidecar = read_json(Path(source["source_sidecar"]))
    surface_gate, gate_report = sidecar_surface_gate(sidecar, query_raw, latent_roi[None, None])
    # [1,1,18,32]: fixed local map support.  The H15 one-token Coupler support
    # is deliberately *not* folded into this map mask; it is added only by the
    # paired outside-lock route in OasisEngine.
    map_mask = latent_roi[None, None] * projective_valid_latent[:, 0] * surface_gate
    if tuple(map_mask.shape) != (1, 1, *LATENT_SHAPE):
        raise RuntimeError(f"H15 noisy map mask shape drifted: {tuple(map_mask.shape)}")
    if not bool(torch.count_nonzero(map_mask).item()):
        raise RuntimeError("H15 reference map has no valid State-Spine support")
    generator = torch.Generator(device=engine.device).manual_seed(int(epsilon_seed))
    epsilon = torch.randn(
        clean_map.shape, generator=generator, device=engine.device,
        dtype=engine.latents.dtype)
    return {
        "clean_map": clean_map,
        "reference_latent": clean_map.clone(),
        "map_mask": map_mask,
        "epsilon": epsilon,
        "patch_mask": patch,
        "support_mask": support,
        "rgb_mask": rgb_mask,
        "geometry": geometry,
        "state72": torch.as_tensor(spec["state72"], device=engine.device,
                                   dtype=engine.latents.dtype),
        "pose6": torch.as_tensor(spec["pose6"], device=engine.device,
                                  dtype=engine.latents.dtype),
        "report": {
            "stale_reference_content_only": bool(stale),
            "correct_query_lifecycle_version": int(spec["version"]),
            "reference_lifecycle_version": int(source["source_version"]),
            "source_tick": int(source["source_tick"]),
            "source_yaw_offset_deg": float(source["source_yaw_offset_deg"]),
            "residual_yaw_deg": float(source["residual_yaw_deg"]),
            "source_rgb_path": _relative(Path(source["source_rgb"])),
            "source_sidecar_path": _relative(Path(source["source_sidecar"])),
            "query_analytic_rgb_roi_pixels": int(rgb_mask.sum()),
            "patch_mask_mass": float(patch.sum().detach().cpu()),
            "support_patch_mask_mass": float(support.sum().detach().cpu()),
            "map_mask_mass": float(map_mask.sum().detach().cpu()),
            "map_mask_coverage": float(map_mask.mean().detach().cpu()),
            "rgb_projective_valid_fraction": float(projective_valid_rgb.mean()),
            "latent_projective_valid_fraction": float(projective_valid_latent.mean().detach().cpu()),
            "projective_equivalent_center_shift_latent_px": float(center_shift),
            "epsilon_seed": int(epsilon_seed),
            **gate_report,
        },
    }


def _adapter_state(adapter: GeometryBoundedSceneConditionedVisualCoupler) -> dict[str, torch.Tensor]:
    return {name: value.detach().clone() for name, value in adapter.state_dict().items()}


def _restore_adapter(adapter: GeometryBoundedSceneConditionedVisualCoupler,
                     state: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, value in adapter.state_dict().items():
            value.copy_(state[name])


def _configure_control(adapter: GeometryBoundedSceneConditionedVisualCoupler,
                       original: dict[str, torch.Tensor], condition: str) -> None:
    _restore_adapter(adapter, original)
    with torch.no_grad():
        if condition in {"expanded_support_map_only", "zero_gate"}:
            adapter.gate.zero_()
        elif condition == "active_zero_output":
            if not bool(torch.count_nonzero(adapter.gate).item()):
                raise RuntimeError("H15 active-zero-output control requires a nonzero trained gate")
            adapter.token_up.weight.zero_()
            if adapter.token_up.bias is not None:
                adapter.token_up.bias.zero_()


def _result_payload(result: dict[str, Any], engine: OasisEngine, *, map_report: dict[str, Any] | None,
                    condition: str, paired_to_frozen: dict[str, Any] | None) -> dict[str, Any]:
    frame = result["frame"].copy()
    latent = engine.latents[:, -1:].detach().float().cpu().clone()
    if not np.isfinite(frame).all() or not torch.isfinite(latent).all():
        raise RuntimeError(f"H15 {condition} produced non-finite output")
    payload: dict[str, Any] = {
        "frame": frame,
        "latent": latent,
        "seconds_raw": float(result["seconds_raw"]),
        "map": map_report,
        "outside_lock_trace": result.get("outside_lock_step_trace", []),
    }
    if map_report is not None:
        paired_frame = result.get("paired_baseline_frame")
        paired_latent = result.get("paired_baseline_latent")
        trace = result.get("outside_lock_step_trace", [])
        if paired_frame is None or paired_latent is None or len(trace) != 10:
            raise RuntimeError("H15 map outside-lock did not return a full paired baseline trace")
        if paired_to_frozen is None:
            raise RuntimeError("H15 map condition requires same-seed frozen baseline")
        payload["paired_baseline_matches_frozen_rgb_bitwise"] = bool(
            np.array_equal(paired_frame, paired_to_frozen["frame"]))
        payload["paired_baseline_matches_frozen_latent_bitwise"] = bool(
            torch.equal(paired_latent, paired_to_frozen["latent"]))
        payload["all_ddim_steps_outside_latent_bitwise"] = bool(all(
            entry.get("outside_latent_bitwise_equal") is True for entry in trace))
        if not all((payload["paired_baseline_matches_frozen_rgb_bitwise"],
                    payload["paired_baseline_matches_frozen_latent_bitwise"],
                    payload["all_ddim_steps_outside_latent_bitwise"])):
            raise RuntimeError("H15 paired outside-lock frozen-baseline invariant failed")
    return payload


def run_plain_condition(
        engine: OasisEngine, spec: dict[str, Any], contract: dict[str, Any], *,
        condition: str, diffusion_seed: int, epsilon_seed: int,
        frozen: dict[str, Any] | None,
) -> dict[str, Any]:
    if condition not in {"frozen_oasis", "original_map_lock"}:
        raise ValueError(f"not a plain H15 condition: {condition}")
    engine.base_seed = int(diffusion_seed)
    engine.reset(_relative(Path(spec["prompt_rgb"])))
    action = aggregate_controller_action(
        contract["evaluation_ticks"], int(spec["action_start_tick"]), int(spec["query_tick"]),
    ).to(device=engine.device, dtype=torch.float32)
    map_report = None
    if condition == "original_map_lock":
        payload = make_reference_map(
            engine, spec, contract, epsilon_seed=epsilon_seed, stale=False)
        engine.set_next_noisy_map_reference(
            payload["clean_map"], payload["map_mask"], payload["epsilon"],
            strength=MAP_STRENGTH, outside_lock=True)
        map_report = payload["report"] | {
            "outside_lock_support": "S_map only",
            "visual_coupler_bundle_queued": False,
        }
    result = engine.step(action)
    output = _result_payload(result, engine, map_report=map_report,
                             condition=condition, paired_to_frozen=frozen)
    output["action"] = action.detach().float().cpu().tolist()
    return output


def run_coupler_condition(
        engine: OasisEngine, adapter: GeometryBoundedSceneConditionedVisualCoupler,
        adapter_original: dict[str, torch.Tensor], spec: dict[str, Any], contract: dict[str, Any], *,
        condition: str, diffusion_seed: int, epsilon_seed: int,
        frozen: dict[str, Any],
) -> dict[str, Any]:
    if condition not in set(CONDITIONS) - {"frozen_oasis", "original_map_lock"}:
        raise ValueError(f"not a H15 Coupler condition: {condition}")
    _configure_control(adapter, adapter_original, condition)
    engine.base_seed = int(diffusion_seed)
    engine.reset(_relative(Path(spec["prompt_rgb"])))
    action = aggregate_controller_action(
        contract["evaluation_ticks"], int(spec["action_start_tick"]), int(spec["query_tick"]),
    ).to(device=engine.device, dtype=torch.float32)
    stale = condition == "stale_version_map"
    payload = make_reference_map(
        engine, spec, contract, epsilon_seed=epsilon_seed, stale=stale)
    target = payload["patch_mask"]
    support = payload["support_mask"]
    reference = payload["reference_latent"]
    if condition == "zero_support":
        target = torch.zeros_like(target)
        support = torch.zeros_like(support)
    if condition == "direct_reference_zero":
        reference = torch.zeros_like(reference)
    engine.set_next_noisy_map_reference(
        payload["clean_map"], payload["map_mask"], payload["epsilon"],
        strength=MAP_STRENGTH, outside_lock=True)
    engine.set_next_reference_visual_coupler_condition(
        payload["state72"], target, reference, payload["pose6"], support)
    result = engine.step(action)
    map_report = payload["report"] | {
        "outside_lock_support": (
            "S_map only" if condition == "zero_support"
            else "S_map union upsample(one-token H15 support)"),
        "visual_coupler_bundle_queued": True,
        "condition_direct_reference_zero": condition == "direct_reference_zero",
        "condition_zero_support": condition == "zero_support",
        "condition_zero_gate": condition in {"expanded_support_map_only", "zero_gate"},
        "condition_active_zero_output": condition == "active_zero_output",
    }
    output = _result_payload(result, engine, map_report=map_report,
                             condition=condition, paired_to_frozen=frozen)
    output["action"] = action.detach().float().cpu().tolist()
    output["adapter_gate"] = float(adapter.gate.detach().cpu())
    output["adapter_token_up_nonzero"] = int(torch.count_nonzero(adapter.token_up.weight).item())
    return output


def _artifact_paths(output: Path, *, spec: dict[str, Any], seed_index: int,
                    condition: str) -> tuple[Path, Path]:
    stem = f"s{seed_index}_v{int(spec['version'])}_q{int(spec['query_index']):02d}_{condition}"
    return output / "generated_before_scoring" / f"{stem}.png", output / "latents_before_scoring" / f"{stem}.pt"


def save_result(
        output: Path, spec: dict[str, Any], *, seed_index: int, condition: str,
        payload: dict[str, Any],
) -> dict[str, Any]:
    frame_path, latent_path = _artifact_paths(
        output, spec=spec, seed_index=seed_index, condition=condition)
    frame_path.parent.mkdir(parents=True, exist_ok=True)
    latent_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(payload["frame"]).save(frame_path)
    torch.save(payload["latent"], latent_path)
    return {
        "frame_path": _relative(frame_path),
        "latent_path": _relative(latent_path),
        "frame_sha256": sha256_file(frame_path),
        "latent_sha256": tensor_sha256(payload["latent"]),
        "seconds_raw": float(payload["seconds_raw"]),
        "action": payload["action"],
        "map": payload.get("map"),
        "paired_baseline_matches_frozen_rgb_bitwise": payload.get(
            "paired_baseline_matches_frozen_rgb_bitwise"),
        "paired_baseline_matches_frozen_latent_bitwise": payload.get(
            "paired_baseline_matches_frozen_latent_bitwise"),
        "all_ddim_steps_outside_latent_bitwise": payload.get(
            "all_ddim_steps_outside_latent_bitwise"),
        "adapter_gate": payload.get("adapter_gate"),
        "adapter_token_up_nonzero": payload.get("adapter_token_up_nonzero"),
    }


def _serialized_spec(spec: dict[str, Any]) -> dict[str, Any]:
    return {
        "query_index": int(spec["query_index"]),
        "version": int(spec["version"]),
        "state_name": str(spec["state_name"]),
        "prompt_tick": int(spec["prompt_tick"]),
        "prompt_rgb_path_dev_r_only": _relative(Path(spec["prompt_rgb"])),
        "action_start_tick": int(spec["action_start_tick"]),
        "query_tick": int(spec["query_tick"]),
        "query_yaw_offset_deg": float(spec["query_yaw_offset_deg"]),
        "map_source_tick": int(spec["map_source_tick"]),
        "map_source_yaw_offset_deg": float(spec["map_source_yaw_offset_deg"]),
        "map_residual_yaw_deg": float(spec["map_residual_yaw_deg"]),
        "map_source_rgb_path_dev_r_only": _relative(Path(spec["map_source_rgb"])),
        "map_source_sidecar_path_dev_r_only": _relative(Path(spec["map_source_sidecar"])),
        "evaluation_target_rgb_path_scoring_only": _relative(
            Path(spec["evaluation_target_rgb_scoring_only"])),
        "state72_schema_version": int(np.asarray(spec["state72"])[0]),
        "pose6": [float(value) for value in np.asarray(spec["pose6"])],
    }


def preflight() -> dict[str, Any]:
    contract = assert_raw_contract()
    specs = query_specs(contract)
    return {
        "protocol": PROTOCOL,
        "status": "PASS_H15_DEV_METADATA_PREFLIGHT_NO_E_RGB",
        "queries": len(specs),
        "versions": list(VERSIONS),
        "fixed_diffusion_seeds": list(DIFFUSION_SEEDS),
        "conditions": list(CONDITIONS),
        "raw_data": {
            "capture_report": _relative(h15_raw.REPORT_PATH),
            "scene_contract_sha256": contract["reference"]["scene_contract_sha256"],
            "reference_session": _relative(contract["reference_session"]),
            "evaluation_session": _relative(contract["evaluation_session"]),
        },
        "information_boundary": {
            "dev_r_rgb_registered_as_prompt_or_reference_only": True,
            "dev_e_rgb_paths_registered_for_cpu_scoring_only": True,
            "dev_e_rgb_opened": False,
            "dev_e_rgb_vae_encoded": False,
            "dev_e_rgb_used_for_inference_or_checkpoint_selection": False,
            "test_accessed": False,
        },
        "queries_metadata": [_serialized_spec(spec) for spec in specs],
    }


def _assert_checkpoint(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    payload = torch.load(resolved, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != (
            "oasis_geometry_bounded_scene_conditioned_visual_coupler_v7"):
        raise RuntimeError("H15 requires a geometry-bounded v7 checkpoint")
    if (int(payload.get("schema_version", -1)) != STATE_SPINE_V2_SCHEMA_VERSION
            or int(payload.get("state_dim", -1)) != STATE_SPINE_V2_DIM
            or int(payload.get("pose_dim", -1)) != 6
            or tuple(payload.get("state_feature_indices", ())) != H15_VISUAL_STATE_INDICES):
        raise RuntimeError("H15 checkpoint has an incompatible State Spine V2 / pose6 schema")
    return resolved


def generate(checkpoint: Path, output: Path) -> None:
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"H15 output already exists; do not overwrite: {output}")
    checkpoint = _assert_checkpoint(checkpoint)
    contract = assert_raw_contract()
    specs = query_specs(contract)
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    # Keep only immutable CPU frozen results while the plain OASIS model is
    # released before loading the Coupler model.  This avoids two 837M stacks
    # co-residing on the 16GB MPS device.
    frozen_by_key: dict[tuple[int, int], dict[str, Any]] = {}
    rows: dict[tuple[int, int], dict[str, Any]] = {}
    plain_engine: OasisEngine | None = None
    try:
        plain_engine = make_engine(checkpoint=None)
        for seed_index, diffusion_seed in enumerate(DIFFUSION_SEEDS):
            for spec in specs:
                key = (seed_index, int(spec["query_index"]))
                epsilon_seed = MAP_EPSILON_SEED + seed_index * 100_000 + int(spec["query_index"])
                frozen = run_plain_condition(
                    plain_engine, spec, contract, condition="frozen_oasis",
                    diffusion_seed=diffusion_seed, epsilon_seed=epsilon_seed, frozen=None)
                frozen_by_key[key] = {"frame": frozen["frame"], "latent": frozen["latent"]}
                original = run_plain_condition(
                    plain_engine, spec, contract, condition="original_map_lock",
                    diffusion_seed=diffusion_seed, epsilon_seed=epsilon_seed, frozen=frozen_by_key[key])
                rows[key] = {
                    "seed_index": seed_index,
                    "diffusion_seed": int(diffusion_seed),
                    "spec": _serialized_spec(spec),
                    "conditions": {
                        "frozen_oasis": save_result(
                            output, spec, seed_index=seed_index,
                            condition="frozen_oasis", payload=frozen),
                        "original_map_lock": save_result(
                            output, spec, seed_index=seed_index,
                            condition="original_map_lock", payload=original),
                    },
                }
                print(json.dumps({
                    "phase": "plain_generated_before_scoring", "seed_index": seed_index,
                    "version": spec["version"], "query_tick": spec["query_tick"],
                }), flush=True)
    finally:
        release_engine(plain_engine)

    coupler_engine: OasisEngine | None = None
    try:
        coupler_engine = make_engine(checkpoint=checkpoint)
        adapter = coupler_engine.spatial_state_adapter
        if not isinstance(adapter, GeometryBoundedSceneConditionedVisualCoupler):
            raise RuntimeError("H15 loaded non-v7 adapter unexpectedly")
        adapter_original = _adapter_state(adapter)
        if not bool(torch.count_nonzero(adapter.gate).item()):
            raise RuntimeError("H15 trained checkpoint has a zero gate; cannot test active residual")
        for seed_index, diffusion_seed in enumerate(DIFFUSION_SEEDS):
            for spec in specs:
                key = (seed_index, int(spec["query_index"]))
                epsilon_seed = MAP_EPSILON_SEED + seed_index * 100_000 + int(spec["query_index"])
                for condition in CONDITIONS[2:]:
                    result = run_coupler_condition(
                        coupler_engine, adapter, adapter_original, spec, contract,
                        condition=condition, diffusion_seed=diffusion_seed,
                        epsilon_seed=epsilon_seed, frozen=frozen_by_key[key])
                    rows[key]["conditions"][condition] = save_result(
                        output, spec, seed_index=seed_index,
                        condition=condition, payload=result)
                _restore_adapter(adapter, adapter_original)
                print(json.dumps({
                    "phase": "coupler_generated_before_scoring", "seed_index": seed_index,
                    "version": spec["version"], "query_tick": spec["query_tick"],
                }), flush=True)
    finally:
        release_engine(coupler_engine)

    ordered_rows = [rows[(seed_index, query_index)]
                    for seed_index in range(len(DIFFUSION_SEEDS))
                    for query_index in range(len(specs))]
    if (len(ordered_rows) != len(DIFFUSION_SEEDS) * len(specs)
            or any(set(row["conditions"]) != set(CONDITIONS) for row in ordered_rows)):
        raise RuntimeError("H15 generation did not produce the fixed complete condition grid")
    manifest = {
        "protocol": PROTOCOL,
        "status": "PASS_H15_DEV_GENERATION_COMPLETE_AWAITING_CPU_SCORING",
        "checkpoint": _relative(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "ddim_steps": 10,
        "sampler": "ddim",
        "coupler_activation_timesteps": [299, 99],
        "fixed_diffusion_seeds": list(DIFFUSION_SEEDS),
        "conditions": list(CONDITIONS),
        "queries_per_seed": len(specs),
        "generated_rows": len(ordered_rows),
        "evaluation_rgb_opened": False,
        "evaluation_rgb_vae_encoded": False,
        "evaluation_rgb_used_for_inference": False,
        "test_accessed": False,
        "information_boundary": {
            "dev_r_rgb_used_only_for_prompt_and_reference": True,
            "dev_e_state_action_analytic_geometry_used": True,
            "dev_e_rgb_opened": False,
            "dev_e_rgb_vae_encoded": False,
            "dev_e_rgb_paths_only_registered_for_later_scoring": True,
            "traditional_overlay_used": False,
            "clean_x0_reference_used": False,
            "generated_reference_writeback_used": False,
        },
        "algorithm": {
            "reference": "version-selected Dev-R RGB -> pure-yaw warp -> frozen VAE latent",
            "map": "noise-level matched local map before frozen OASIS forward",
            "outside_lock": "original S_map or S_map union upsample(one-token Coupler support)",
            "coupler": "H15 v7 bundle only at DDIM timesteps 299 and 99; no history persistence",
            "stale_control": "correct query state/geometry/epsilon retained; reference map and direct reference lifecycle content replaced",
        },
        "rows": ordered_rows,
        "elapsed_seconds": time.perf_counter() - started,
    }
    write_json(output / "generation_manifest.json", manifest)
    write_json(output / "generation_complete_before_scoring.json", {
        "protocol": PROTOCOL,
        "status": manifest["status"],
        "evaluation_rgb_opened": False,
        "generated_rows": len(ordered_rows),
        "generation_manifest": _relative(output / "generation_manifest.json"),
    })
    print(json.dumps({
        "status": manifest["status"], "output": _relative(output),
        "evaluation_rgb_opened": False,
    }, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="H15 generation-only Dev R/E boundary-residual evaluator")
    parser.add_argument("--preflight", action="store_true",
                        help="validate only metadata/geometry; never opens Dev-E RGB")
    parser.add_argument("--generate-only", action="store_true",
                        help="run frozen MPS generation, write manifest, then stop before Dev-E RGB")
    parser.add_argument("--checkpoint", type=Path,
                        help="required H15 v7 checkpoint for --generate-only")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.preflight:
        if args.generate_only:
            raise ValueError("--preflight and --generate-only are mutually exclusive")
        print(json.dumps(preflight(), indent=2, ensure_ascii=False))
        return
    if not args.generate_only:
        raise RuntimeError(
            "H15 generation is deliberately process-isolated. Use --generate-only, "
            "then run score_state_spine_h15_reference_boundary_dev.py separately.")
    if args.checkpoint is None:
        raise RuntimeError("--checkpoint is required; H15 generation is inert without it")
    generate(args.checkpoint, args.output.expanduser().resolve())


if __name__ == "__main__":
    main()
