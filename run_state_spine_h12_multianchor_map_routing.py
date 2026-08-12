#!/usr/bin/env python3
"""H12: fixed multi-anchor, reference-conditioned local map routing pilot.

This is the single visual experiment unlocked by the passing H12 raw-data
pair.  It answers a narrow question only: in one fixed real-Minecraft scene,
does a *clean, immutable, version-selected* reference anchor selected by the
State Spine improve frozen-OASIS local rendering at interleaved query yaws?

The reference and evaluation sessions are separate world resets.  Reference
RGB may be VAE encoded; evaluation RGB is deliberately not opened until every
paired OASIS rollout has finished.  There is no trainable module, no generated
write-back, no clean-x0 replacement, and no traditional pixel overlay.

This is a routing diagnostic, not a held-out generalization claim, learned 3D
memory, or full interactive rollout benchmark.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

import run_minecraft_pose_h12_reference_eval_pilot as h12
import run_state_spine_h11_noisy_map_sampler as h11_map
from build_state_spine_h11_sequence_cache import aggregate_controller_action
from oasis_engine import OasisEngine
from run_state_spine_p13h0_voxel_visibility_audit import cube_mask
from run_state_spine_p6c_projective_warp import projective_yaw_warp
from trusted_multiview_reference import _encode_rgb, warp_rgb_pure_yaw
from video_io import write_video


ROOT = Path(__file__).resolve().parent
H12_OUTPUT = ROOT / "outputs/state_spine_h12_reference_eval_pilot"
H12_REPORT = H12_OUTPUT / "report.json"
H12_PLAN = H12_OUTPUT / "plan.json"
DEFAULT_OUTPUT = ROOT / "outputs/state_spine_h12_multianchor_map_routing_r1"

SEED = 2026081012
MAP_STRENGTH = 1.0
MAX_MASK_COVERAGE = 0.038733
MAX_OUTSIDE_PAIRED_CHANGE = 1.0 / 255.0
MIN_MEAN_ROI_REDUCTION = 0.05
MIN_IMPROVED_QUERY_FRACTION = 0.75
FRAME_SHAPE = (360, 640, 3)
LATENT_SHAPE = (18, 32)
# v1/destroyed and v2/placed are the interaction states. v0 is deliberately
# excluded: it is a raw alignment calibration, not a visual routing claim.
VISUAL_STATES = (1, 2)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        frame = np.asarray(image.convert("RGB"), dtype=np.uint8)
    if frame.shape != FRAME_SHAPE:
        raise RuntimeError(f"unexpected H12 RGB shape {frame.shape}: {path}")
    return frame


def exact_rgb_paths(session: Path) -> dict[int, Path]:
    paths: dict[int, Path] = {}
    for item in h12.h11.load_jsonl(session / "rgb.jsonl"):
        tick = int(item["latest_tick_index"])
        path = session / item["path"]
        if tick in paths or not path.is_file():
            raise RuntimeError(f"invalid H12 RGB index at t{tick}: {session}")
        paths[tick] = path
    return paths


def sidecar_path(session: Path, version: int, tick: int) -> Path:
    path = session / f"scene_voxels_v{version:03d}_t{tick:03d}.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def wrapped_yaw_delta(current: float, origin: float) -> float:
    return h12.h11.wrapped_yaw_delta(current, origin)


def normalized_roi_mae(left: np.ndarray, right: np.ndarray, mask: np.ndarray) -> float:
    selected = mask > 0
    if not np.any(selected):
        raise RuntimeError("empty H12 local RGB ROI")
    return float(np.mean(np.abs(
        left.astype(np.float32)[selected] - right.astype(np.float32)[selected]
    )) / 255.0)


def h12_sources() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Load only accepted H12 raw-session metadata; never load a target RGB."""
    report = read_json(H12_REPORT)
    plan = read_json(H12_PLAN)
    if report.get("status") != "PASS_H12_INDEPENDENT_REFERENCE_EVAL_DATA_PILOT":
        raise RuntimeError("H12 raw reference/evaluation pair is not passing")
    if any(report.get(key) is not False for key in (
        "oasis_or_vae_called", "visual_coupler_training_performed",
        "reference_bank_built", "test_accessed",
    )):
        raise RuntimeError("H12 raw report information boundary changed")
    pair = report.get("pair_raw_data_quality", {})
    if pair.get("pass") is not True:
        raise RuntimeError("H12 raw R/E alignment is not passing")
    rows = {row["capture_role"]: row for row in plan.get("episodes", [])}
    if set(rows) != {"reference", "evaluation"}:
        raise RuntimeError("H12 plan no longer contains exactly one R/E pair")
    reference, evaluation = rows["reference"], rows["evaluation"]
    if (reference.get("status") != "PASS" or evaluation.get("status") != "PASS"
            or reference["scene_contract_sha256"] != evaluation["scene_contract_sha256"]):
        raise RuntimeError("H12 selected R/E pair is not an accepted shared-world pair")
    return reference, evaluation, report


def assert_raw_contract(
        reference: dict[str, Any], evaluation: dict[str, Any],
) -> tuple[Path, Path, list[dict[str, Any]], list[dict[str, Any]], dict[int, Path], dict[int, Path]]:
    reference_session = ROOT / reference["session"]
    evaluation_session = ROOT / evaluation["session"]
    reference_ticks = h12.h11.load_jsonl(reference_session / "ticks.jsonl")
    evaluation_ticks = h12.h11.load_jsonl(evaluation_session / "ticks.jsonl")
    if len(reference_ticks) != h12.MAX_TICKS or len(evaluation_ticks) != h12.MAX_TICKS:
        raise RuntimeError("H12 raw session tick count changed")
    if any(bool(tick.get("paused", False)) for tick in reference_ticks + evaluation_ticks):
        raise RuntimeError("H12 map routing refuses a paused raw session")
    reference_rgb = exact_rgb_paths(reference_session)
    evaluation_rgb = exact_rgb_paths(evaluation_session)
    for version in VISUAL_STATES:
        ref_center = int(reference["center_calibration_ticks_by_version"][str(version)])
        eval_queries = [int(value) for value in evaluation["anchor_ticks_by_version"][str(version)]]
        ref_anchors = [int(value) for value in reference["anchor_ticks_by_version"][str(version)]]
        if not {ref_center, *ref_anchors}.issubset(reference_rgb):
            raise RuntimeError(f"H12 reference RGB missing v{version} anchor")
        # E RGB paths are registered here for later scoring only.  They must
        # not be opened in this function or in map/rollout construction.
        if not set(eval_queries).issubset(evaluation_rgb):
            raise RuntimeError(f"H12 evaluation RGB missing v{version} query")
        expected_present = version == 2
        for tick in [ref_center, *ref_anchors]:
            state = reference_ticks[tick]["tracked_voxel"]
            if (int(state["object_lifecycle_version"]) != version
                    or bool(state["present"]) is not expected_present):
                raise RuntimeError(f"H12 reference state mismatch at v{version}/t{tick}")
        for tick in eval_queries:
            state = evaluation_ticks[tick]["tracked_voxel"]
            if (int(state["object_lifecycle_version"]) != version
                    or bool(state["present"]) is not expected_present):
                raise RuntimeError(f"H12 evaluation state mismatch at v{version}/t{tick}")
    return (reference_session, evaluation_session, reference_ticks,
            evaluation_ticks, reference_rgb, evaluation_rgb)


def choose_reference_anchor(
        reference: dict[str, Any], reference_ticks: list[dict[str, Any]],
        version: int, query_yaw_offset_deg: float,
) -> tuple[int, float, float]:
    """Select nearest R yaw strictly from State-Spine camera metadata."""
    center_tick = int(reference["center_calibration_ticks_by_version"][str(version)])
    center_yaw = float(reference_ticks[center_tick]["player"]["yaw_deg"])
    candidates: list[tuple[float, float, int]] = []
    for tick in reference["anchor_ticks_by_version"][str(version)]:
        source_yaw = wrapped_yaw_delta(
            float(reference_ticks[int(tick)]["player"]["yaw_deg"]), center_yaw)
        # tuple order makes yaw ties deterministic (lower yaw first), without
        # observing any evaluation RGB.
        candidates.append((abs(query_yaw_offset_deg - source_yaw), source_yaw, int(tick)))
    _, source_offset, source_tick = min(candidates)
    residual = float(query_yaw_offset_deg - source_offset)
    if abs(residual) > 3.001:
        raise RuntimeError(f"H12 nearest-anchor residual exceeded 3 degrees: {residual}")
    return source_tick, source_offset, residual


def query_specs(
        reference: dict[str, Any], evaluation: dict[str, Any],
        reference_ticks: list[dict[str, Any]], evaluation_ticks: list[dict[str, Any]],
        reference_rgb: dict[int, Path], reference_session: Path,
) -> list[dict[str, Any]]:
    """Build all inputs from R RGB plus State Spine/R/E metadata only."""
    specs: list[dict[str, Any]] = []
    for version in VISUAL_STATES:
        ref_center_tick = int(reference["center_calibration_ticks_by_version"][str(version)])
        eval_center_tick = int(evaluation["center_calibration_ticks_by_version"][str(version)])
        ref_center = reference_ticks[ref_center_tick]["player"]
        eval_center = evaluation_ticks[eval_center_tick]["player"]
        if (not np.allclose(ref_center["eye_position"], eval_center["eye_position"], atol=1.0e-6)
                or not math.isclose(float(ref_center["pitch_deg"]), float(eval_center["pitch_deg"]), abs_tol=1.0e-6)):
            raise RuntimeError(f"H12 R/E central pose differs for v{version}")
        ref_center_yaw = float(ref_center["yaw_deg"])
        eval_center_yaw = float(eval_center["yaw_deg"])
        for query_tick_raw in evaluation["anchor_ticks_by_version"][str(version)]:
            query_tick = int(query_tick_raw)
            query = evaluation_ticks[query_tick]["player"]
            if any(
                bool(evaluation_ticks[tick]["input_state"]["attack"])
                or bool(evaluation_ticks[tick]["input_state"]["use"])
                for tick in range(eval_center_tick + 1, query_tick + 1)
            ):
                raise RuntimeError(
                    "H12 stable-view action interval unexpectedly contains an interaction")
            if (not np.allclose(query["eye_position"], eval_center["eye_position"], atol=1.0e-6)
                    or not math.isclose(float(query["pitch_deg"]), float(eval_center["pitch_deg"]), abs_tol=1.0e-6)):
                raise RuntimeError(f"H12 v{version}/t{query_tick} is not pure yaw")
            query_offset = wrapped_yaw_delta(float(query["yaw_deg"]), eval_center_yaw)
            source_tick, source_offset, residual = choose_reference_anchor(
                reference, reference_ticks, version, query_offset)
            if source_tick > query_tick:
                raise RuntimeError(
                    "H12 reference selector chose a future-tick anchor; "
                    "the fixed causal ordering contract is violated")
            source = reference_ticks[source_tick]["player"]
            if (not np.allclose(source["eye_position"], ref_center["eye_position"], atol=1.0e-6)
                    or not math.isclose(float(source["pitch_deg"]), float(ref_center["pitch_deg"]), abs_tol=1.0e-6)):
                raise RuntimeError(f"H12 R v{version}/t{source_tick} is not pure yaw")
            source_sidecar = sidecar_path(reference_session, version, source_tick)
            # The source map must have the same version as the query.  This
            # check rejects an intact/placed image accidentally serving v1.
            payload = read_json(source_sidecar)
            if int(payload.get("tracked_object_version", -1)) != version:
                raise RuntimeError("H12 map selected a stale object version")
            specs.append({
                "version": version,
                "state_name": "destroyed" if version == 1 else "placed",
                "prompt_tick": ref_center_tick,
                "prompt_rgb": reference_rgb[ref_center_tick],
                "query_tick": query_tick,
                "query_yaw_offset_deg": query_offset,
                "map_source_tick": source_tick,
                "map_source_yaw_offset_deg": source_offset,
                "map_residual_yaw_deg": residual,
                "map_source_rgb": reference_rgb[source_tick],
                "map_source_sidecar": source_sidecar,
                "action_start_tick": eval_center_tick,
                "source_yaw_deg": float(source["yaw_deg"]),
                "query_yaw_deg": float(query["yaw_deg"]),
            })
    return specs


def latent_roi_mask(
        raw_tick: dict[str, Any], device: torch.device, dtype: torch.dtype,
) -> tuple[torch.Tensor, np.ndarray, dict[str, Any]]:
    mask, geometry = cube_mask(raw_tick)
    if not geometry["visible"] or geometry["bbox"] is None or not int(mask.sum()):
        raise RuntimeError("H12 query State-Spine aperture is not visible")
    value = torch.from_numpy(mask.astype(np.float32) / 255.0).to(
        device=device, dtype=dtype)[None, None]
    latent = F.interpolate(value, size=LATENT_SHAPE, mode="area")
    return latent, mask.astype(bool), geometry


def make_map_condition(
        engine: OasisEngine, spec: dict[str, Any], query_tick: dict[str, Any], *, epsilon_seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray, dict[str, Any]]:
    """Create pose-warped R map and strict local State-Spine mask.

    This function opens exactly one **R** RGB source.  It receives an E tick
    only for camera/state geometry, never for RGB/latent content.
    """
    source_rgb = load_rgb(spec["map_source_rgb"])
    warped_rgb, projective_valid_rgb = warp_rgb_pure_yaw(
        source_rgb, spec["map_residual_yaw_deg"])
    clean_map = _encode_rgb(engine, warped_rgb)
    # Content is RGB-warped once then VAE-encoded.  Obtain the validity
    # footprint from the *unwarped* source latent under that same one warp;
    # applying the homography to ``clean_map`` would accidentally turn the
    # validity mask by a second residual yaw.
    source_latent = _encode_rgb(engine, source_rgb)
    _, projective_valid_latent, center_shift = projective_yaw_warp(
        source_latent, spec["map_residual_yaw_deg"])
    latent_roi, rgb_mask, geometry = latent_roi_mask(
        query_tick, engine.device, engine.latents.dtype)
    source_sidecar = read_json(spec["map_source_sidecar"])
    surface_gate, gate_report = h11_map.sidecar_surface_gate(
        source_sidecar, query_tick, latent_roi)
    map_mask = latent_roi * projective_valid_latent[:, 0] * surface_gate
    coverage = float(map_mask.mean().detach().cpu())
    if coverage <= 0.0 or coverage > MAX_MASK_COVERAGE:
        raise RuntimeError(
            f"H12 map coverage {coverage:.6f} violates fixed local bound")
    generator = torch.Generator(device=engine.device).manual_seed(int(epsilon_seed))
    epsilon = torch.randn(
        clean_map.shape, generator=generator, device=engine.device,
        dtype=engine.latents.dtype)
    return clean_map, map_mask, epsilon, rgb_mask, {
        "source_rgb_path": str(spec["map_source_rgb"].relative_to(ROOT)),
        "source_rgb_sha256": sha256(spec["map_source_rgb"]),
        "source_sidecar_path": str(spec["map_source_sidecar"].relative_to(ROOT)),
        "source_tick": spec["map_source_tick"],
        "source_yaw_offset_deg": spec["map_source_yaw_offset_deg"],
        "query_yaw_offset_deg": spec["query_yaw_offset_deg"],
        "residual_yaw_deg": spec["map_residual_yaw_deg"],
        "rgb_projective_valid_fraction": float(projective_valid_rgb.mean()),
        "latent_projective_valid_fraction": float(projective_valid_latent.mean().detach().cpu()),
        "projective_equivalent_center_shift_latent_px": float(center_shift),
        "analytic_rgb_roi_pixels": int(rgb_mask.sum()),
        "analytic_latent_roi_mass": float(latent_roi.sum().detach().cpu()),
        "map_mask_mass": float(map_mask.sum().detach().cpu()),
        "map_mask_coverage": coverage,
        "epsilon_seed": int(epsilon_seed),
        **gate_report,
    }


def generate_one(
        engine: OasisEngine, spec: dict[str, Any], evaluation_ticks: list[dict[str, Any]], *,
        condition: str, task_seed: int,
) -> dict[str, Any]:
    if condition not in {"oasis", "zero_map", "noisy_map"}:
        raise ValueError(f"unknown H12 condition: {condition}")
    engine.base_seed = int(task_seed)
    engine.reset(str(spec["prompt_rgb"]))
    action = aggregate_controller_action(
        evaluation_ticks, int(spec["action_start_tick"]), int(spec["query_tick"]),
    ).to(device=engine.device, dtype=torch.float32)
    if condition == "oasis":
        # Strict no-bank baseline: it receives the same allowed R central
        # prompt/action but never opens or VAE-encodes the selected R map.
        _, rgb_mask, _ = latent_roi_mask(
            evaluation_ticks[int(spec["query_tick"])], engine.device, engine.latents.dtype)
        map_report = {"reference_map_constructed": False}
    else:
        clean_map, map_mask, epsilon, rgb_mask, map_report = make_map_condition(
            engine, spec, evaluation_ticks[int(spec["query_tick"])],
            epsilon_seed=SEED + int(spec["version"]) * 10_000 + int(spec["query_tick"]),
        )
        if condition == "zero_map":
            engine.set_next_noisy_map_reference(
                clean_map, torch.zeros_like(map_mask), epsilon, strength=MAP_STRENGTH)
        else:
            engine.set_next_noisy_map_reference(
                clean_map, map_mask, epsilon, strength=MAP_STRENGTH)
    started = time.perf_counter()
    result = engine.step(action)
    if not np.isfinite(result["frame"]).all() or not torch.isfinite(engine.latents[:, -1:]).all():
        raise RuntimeError("H12 noisy-map rollout produced non-finite output")
    return {
        "frame": result["frame"].copy(),
        "latent": engine.latents[:, -1:].detach().float().cpu().clone(),
        "rgb_mask": rgb_mask,
        "map": map_report,
        "action": action.detach().float().cpu().tolist(),
        "seconds_raw": float(result["seconds_raw"]),
        "elapsed_seconds": time.perf_counter() - started,
    }


def frame_metrics(generated: np.ndarray, target: np.ndarray, rgb_mask: np.ndarray) -> dict[str, Any]:
    if generated.shape != FRAME_SHAPE or target.shape != FRAME_SHAPE:
        raise RuntimeError("H12 generated/target RGB shape changed")
    if rgb_mask.shape != FRAME_SHAPE[:2] or not np.any(rgb_mask):
        raise RuntimeError("H12 invalid local RGB ROI")
    error = np.abs(generated.astype(np.float32) - target.astype(np.float32)) / 255.0
    return {
        "rgb_roi_mae": float(error[rgb_mask].mean()),
        "rgb_outside_mae": float(error[~rgb_mask].mean()),
        "rgb_roi_pixels": int(rgb_mask.sum()),
    }


def make_contact(output: Path, rows: list[dict[str, Any]]) -> Path:
    width, height = 160, 90
    canvas = Image.new("RGB", (width * 5, 22 + height * len(rows)), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 4), "H12 R-bank map routing | target / R source / frozen / zero / noisy-map", fill="black")
    for row_index, row in enumerate(rows):
        target = Image.fromarray(load_rgb(row["_target_path"])).resize((width, height))
        source = Image.fromarray(load_rgb(row["_source_path"])).resize((width, height))
        images = (
            target, source,
            Image.fromarray(row["baseline"]["frame"]).resize((width, height)),
            Image.fromarray(row["zero_map"]["frame"]).resize((width, height)),
            Image.fromarray(row["noisy_map"]["frame"]).resize((width, height)),
        )
        y = 22 + row_index * height
        for column, image in enumerate(images):
            canvas.paste(image, (column * width, y))
        draw.text((3, y + 3), f"v{row['version']} q{row['query_tick']}", fill="white")
    path = output / "h12_multianchor_routing_contact.png"
    canvas.save(path)
    return path


def write_state_videos(output: Path, rows: list[dict[str, Any]]) -> dict[str, str]:
    paths: dict[str, str] = {}
    for version in VISUAL_STATES:
        subset = [row for row in rows if row["version"] == version]
        for condition_key, name in (("baseline", "oasis"), ("noisy_map", "noisy_map")):
            path = output / f"h12_v{version}_{name}.mp4"
            write_video(path, np.stack([row[condition_key]["frame"] for row in subset]), fps=3)
            paths[f"v{version}_{name}"] = str(path.relative_to(ROOT))
    return paths


def preflight() -> dict[str, Any]:
    reference, evaluation, report = h12_sources()
    (reference_session, evaluation_session, reference_ticks, evaluation_ticks,
     reference_rgb, evaluation_rgb) = assert_raw_contract(reference, evaluation)
    specs = query_specs(
        reference, evaluation, reference_ticks, evaluation_ticks,
        reference_rgb, reference_session)
    started = time.perf_counter()
    return {
        "protocol": "state_spine_h12_multianchor_noisy_map_routing_v1",
        "raw_data_report": str(H12_REPORT.relative_to(ROOT)),
        "scene_contract_sha256": reference["scene_contract_sha256"],
        "reference_session": str(reference_session.relative_to(ROOT)),
        "evaluation_session": str(evaluation_session.relative_to(ROOT)),
        "reference_anchor_count": sum(
            len(reference["anchor_ticks_by_version"][str(version)])
            for version in VISUAL_STATES),
        "evaluation_query_count": len(specs),
        "query_specs": [{
            key: value for key, value in spec.items()
            if key not in {"prompt_rgb", "map_source_rgb", "map_source_sidecar"}
        } | {
            "prompt_rgb": str(spec["prompt_rgb"].relative_to(ROOT)),
            "map_source_rgb": str(spec["map_source_rgb"].relative_to(ROOT)),
            "map_source_sidecar": str(spec["map_source_sidecar"].relative_to(ROOT)),
            "evaluation_target_rgb_registered_but_not_opened": str(
                evaluation_rgb[spec["query_tick"]].relative_to(ROOT)),
        } for spec in specs],
        "checks": {
            "accepted_h12_raw_pair": report["status"]
            == "PASS_H12_INDEPENDENT_REFERENCE_EVAL_DATA_PILOT",
            "shared_world_contract": reference["scene_contract_sha256"]
            == evaluation["scene_contract_sha256"],
            "evaluation_rgb_not_opened_in_preflight": True,
            "test_accessed": False,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.preflight:
        print(json.dumps(preflight(), indent=2))
        return
    if not torch.backends.mps.is_available():
        raise RuntimeError("H12 routing diagnostic requires local MPS")
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"output already exists; preserve prior result: {output}")
    output.mkdir(parents=True, exist_ok=True)

    reference, evaluation, raw_report = h12_sources()
    (reference_session, evaluation_session, reference_ticks, evaluation_ticks,
     reference_rgb, evaluation_rgb) = assert_raw_contract(reference, evaluation)
    specs = query_specs(
        reference, evaluation, reference_ticks, evaluation_ticks,
        reference_rgb, reference_session)
    started = time.perf_counter()

    engine = OasisEngine(
        context_frames=8, ddim_steps=10, window_mode="exact", sampler="ddim",
        oasis_ckpt="oasis500m.pt", vae_ckpt="vit-l-20.pt")
    engine.model.requires_grad_(False)
    engine.vae.requires_grad_(False)
    if engine.spatial_state_adapter is not None or engine.memory:
        raise RuntimeError("H12 routing requires Coupler and WorldMem disabled")

    # Phase 1: all three paired generations.  No evaluation RGB tensor is
    # opened until this entire loop completes.
    generated: list[dict[str, Any]] = []
    for index, spec in enumerate(specs):
        task_seed = SEED + 100_000 * index
        baseline = generate_one(
            engine, spec, evaluation_ticks, condition="oasis", task_seed=task_seed)
        zero_map = generate_one(
            engine, spec, evaluation_ticks, condition="zero_map", task_seed=task_seed)
        neutrality = {
            "rgb_bitwise": np.array_equal(baseline["frame"], zero_map["frame"]),
            "latent_bitwise": torch.equal(baseline["latent"], zero_map["latent"]),
        }
        if not all(neutrality.values()):
            raise RuntimeError(f"H12 zero-map path is not neutral at query t{spec['query_tick']}")
        noisy_map = generate_one(
            engine, spec, evaluation_ticks, condition="noisy_map", task_seed=task_seed)
        generated.append({
            **spec,
            "baseline": baseline,
            "zero_map": zero_map,
            "noisy_map": noisy_map,
            "neutrality": neutrality,
        })

    # Phase 2: scoring opens evaluation RGB after all generated outputs exist.
    scored: list[dict[str, Any]] = []
    for row in generated:
        target_path = evaluation_rgb[int(row["query_tick"])]
        target = load_rgb(target_path)
        rgb_mask = row["baseline"]["rgb_mask"]
        baseline_metrics = frame_metrics(row["baseline"]["frame"], target, rgb_mask)
        map_metrics = frame_metrics(row["noisy_map"]["frame"], target, rgb_mask)
        paired = np.abs(
            row["noisy_map"]["frame"].astype(np.float32)
            - row["baseline"]["frame"].astype(np.float32)
        ) / 255.0
        reduction = (baseline_metrics["rgb_roi_mae"] - map_metrics["rgb_roi_mae"]) / max(
            baseline_metrics["rgb_roi_mae"], 1.0e-12)
        scored.append({
            key: value for key, value in row.items()
            if key not in {"prompt_rgb", "map_source_rgb", "map_source_sidecar"}
        } | {
            "prompt_rgb_path": str(row["prompt_rgb"].relative_to(ROOT)),
            "map_source_rgb_path": str(row["map_source_rgb"].relative_to(ROOT)),
            "map_source_sidecar_path": str(row["map_source_sidecar"].relative_to(ROOT)),
            "evaluation_target_rgb_path_scoring_only": str(target_path.relative_to(ROOT)),
            "baseline_metrics": baseline_metrics,
            "noisy_map_metrics": map_metrics,
            "roi_mae_relative_reduction_vs_oasis": float(reduction),
            "outside_paired_change_mae": float(paired[~rgb_mask].mean()),
            # Private values retained just through artifact construction,
            # removed before JSON serialization below.
            "_target_path": target_path,
            "_source_path": row["map_source_rgb"],
        })

    aggregate_by_state: dict[str, Any] = {}
    for version in VISUAL_STATES:
        rows = [row for row in scored if row["version"] == version]
        baseline = np.asarray([row["baseline_metrics"]["rgb_roi_mae"] for row in rows])
        mapped = np.asarray([row["noisy_map_metrics"]["rgb_roi_mae"] for row in rows])
        reductions = np.asarray([row["roi_mae_relative_reduction_vs_oasis"] for row in rows])
        outside = np.asarray([row["outside_paired_change_mae"] for row in rows])
        aggregate_by_state[str(version)] = {
            "state": "destroyed" if version == 1 else "placed",
            "frames": len(rows),
            "baseline_rgb_roi_mae_mean": float(baseline.mean()),
            "noisy_map_rgb_roi_mae_mean": float(mapped.mean()),
            "roi_mae_relative_reduction_mean": float(
                (baseline.mean() - mapped.mean()) / max(baseline.mean(), 1.0e-12)),
            "queries_with_roi_improvement": int(np.sum(reductions > 0.0)),
            "query_roi_improvement_fraction": float(np.mean(reductions > 0.0)),
            "outside_paired_change_mae_mean": float(outside.mean()),
            "outside_paired_change_mae_max": float(outside.max()),
            "map_mask_coverage_max": float(max(
                row["noisy_map"]["map"]["map_mask_coverage"] for row in rows)),
        }

    checks = {
        "zero_map_rgb_latent_bitwise_neutral_all_queries": all(
            row["neutrality"]["rgb_bitwise"] and row["neutrality"]["latent_bitwise"]
            for row in scored),
        "all_map_masks_within_authoritative_local_bound": all(
            row["noisy_map"]["map"]["map_mask_coverage"] <= MAX_MASK_COVERAGE
            for row in scored),
        "destroyed_roi_improves_ge_5pct": (
            aggregate_by_state["1"]["roi_mae_relative_reduction_mean"]
            >= MIN_MEAN_ROI_REDUCTION),
        "placed_roi_improves_ge_5pct": (
            aggregate_by_state["2"]["roi_mae_relative_reduction_mean"]
            >= MIN_MEAN_ROI_REDUCTION),
        "destroyed_at_least_75pct_queries_improve": (
            aggregate_by_state["1"]["query_roi_improvement_fraction"]
            >= MIN_IMPROVED_QUERY_FRACTION),
        "placed_at_least_75pct_queries_improve": (
            aggregate_by_state["2"]["query_roi_improvement_fraction"]
            >= MIN_IMPROVED_QUERY_FRACTION),
        "destroyed_outside_paired_change_le_1_over_255": (
            aggregate_by_state["1"]["outside_paired_change_mae_mean"]
            <= MAX_OUTSIDE_PAIRED_CHANGE),
        "placed_outside_paired_change_le_1_over_255": (
            aggregate_by_state["2"]["outside_paired_change_mae_mean"]
            <= MAX_OUTSIDE_PAIRED_CHANGE),
    }
    status = (
        "PASS_H12_MULTIANCHOR_MAP_ROUTING_TRAIN_GATE"
        if all(checks.values()) else "NO_GO_H12_MULTIANCHOR_MAP_ROUTING_TRAIN_GATE"
    )
    contact = make_contact(output, scored)
    videos = write_state_videos(output, scored)

    serialized_rows = []
    for row in scored:
        serialized_rows.append({
            key: value for key, value in row.items()
            if key not in {"baseline", "zero_map", "noisy_map", "_target_path", "_source_path"}
        } | {
            "baseline": {
                key: value for key, value in row["baseline"].items()
                if key not in {"frame", "latent", "rgb_mask"}
            },
            "zero_map": {
                key: value for key, value in row["zero_map"].items()
                if key not in {"frame", "latent", "rgb_mask"}
            },
            "noisy_map": {
                key: value for key, value in row["noisy_map"].items()
                if key not in {"frame", "latent", "rgb_mask"}
            },
        })
    report = {
        "protocol": "state_spine_h12_multianchor_noisy_map_routing_v1",
        "status": status,
        "scope": (
            "One fixed scene, independent R/E trajectories, local small-overlap "
            "queries for destroyed and placed states. This is reference-conditioned "
            "routing evidence, not learned persistence or cross-scene generalization."
        ),
        "single_changed_variable": (
            "H12 State-Spine-selected nearest clean reference anchor replaces the "
            "particle-contaminated single H11 source; sampling remains the fixed "
            "pre-forward noise-matched local map condition."
        ),
        "information_boundary": {
            "test_accessed": False,
            "training_performed": False,
            "trainable_parameter_count": 0,
            "oasis_frozen": True,
            "vae_frozen": True,
            "visual_coupler_enabled": False,
            "generated_map_writes": 0,
            "clean_x0_reference_enabled": False,
            "evaluation_rgb_opened_only_after_all_paired_generation": True,
            "evaluation_rgb_vae_encoded": False,
            "evaluation_rgb_used_for_reference_selection": False,
            "evaluation_nonvisual_inputs": (
                "State Spine camera/action/tombstone projection only; no E RGB, "
                "depth, surface labels, or sidecars construct the map"
            ),
            "reference_source_role_only": True,
        },
        "sampling": {
            "sampler": "ddim",
            "ddim_steps": 10,
            "context_frames": 8,
            "map_strength": MAP_STRENGTH,
            "formula": "x_t <- x_t + M*(sqrt(alpha_t)*z_map0 + sqrt(1-alpha_t)*epsilon_map - x_t)",
            "mask": (
                "analytic target ROI * pose-warp valid footprint * State-Spine "
                "sidecar mapped-surface gate"
            ),
            "max_mask_coverage": MAX_MASK_COVERAGE,
            "reference_selection": "same lifecycle version + nearest R yaw; max residual 3 degrees",
            "epsilon_policy": "one external seed per output, fixed through all DDIM steps",
        },
        "pre_registered_gate": {
            "both_destroyed_and_placed_mean_roi_reduction_min": MIN_MEAN_ROI_REDUCTION,
            "minimum_query_improvement_fraction_each_state": MIN_IMPROVED_QUERY_FRACTION,
            "maximum_mean_outside_paired_change_each_state": MAX_OUTSIDE_PAIRED_CHANGE,
            "no_strength_mask_or_anchor_selection_sweep": True,
        },
        "raw_h12_data_report": str(H12_REPORT.relative_to(ROOT)),
        "raw_h12_scene_contract_sha256": reference["scene_contract_sha256"],
        "checks": checks,
        "aggregate_by_state": aggregate_by_state,
        "queries": serialized_rows,
        "artifacts": {
            "contact": str(contact.relative_to(ROOT)),
            "videos": videos,
        },
        "runtime_seconds": time.perf_counter() - started,
    }
    write_json(output / "report.json", report)
    print(json.dumps({"status": status, "checks": checks, "aggregate_by_state": aggregate_by_state}, indent=2))


if __name__ == "__main__":
    main()
