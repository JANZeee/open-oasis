#!/usr/bin/env python3
"""P1: conservative voxel-correspondence routing on the existing H15 Dev pair.

This is intentionally a *zero-training* experiment.  It keeps the frozen
OASIS/VAE, H15's version-selected pure-yaw reference, DDIM10 sampler, action,
prompt, epsilon seed, and two-stream outside lock fixed.  The sole algorithmic
change is the reference-map support:

* ``current_binary_surface_map`` reproduces the H15 source-sidecar centre-ray
  gate;
* ``uniform_mass_attenuation`` weakens that same map by the geometry router's
  total mass, but does not change its spatial support;
* ``voxel_correspondence_router`` transports only a token when 75% or more of
  its fixed 4x4 analytic-aperture samples resolve to a first solid query voxel
  that is also recorded as the first hit in the selected source surface label.

The latter uses Dev-R RGB/sidecars and Dev-E State-Spine camera metadata only.
It never opens Dev-E RGB until the separate ``--stage score`` command sees a
complete immutable generation manifest.  It is a reused development diagnostic,
not a sealed test or a claim of generic 3-D memory.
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
from PIL import Image, ImageDraw

import run_state_spine_h15_reference_boundary_dev as h15
import train_state_spine_h15_reference_boundary as h15_train
from run_state_spine_h11_noisy_map_sampler import sidecar_surface_gate
from run_state_spine_p13h0_voxel_visibility_audit import cube_mask
from run_state_spine_p13h3_deocclusion_coverage import point_to_ray
from score_state_spine_h15_reference_boundary_dev import (
    OUTSIDE_LIMIT,
    frame_metrics,
    paired_change_metrics,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "outputs/state_spine_p1_visibility_router_dev_r2"
PROTOCOL = "state_spine_p1_conservative_voxel_correspondence_router_v2"
CONDITIONS = (
    "frozen_oasis",
    "current_binary_surface_map",
    "uniform_mass_attenuation",
    "voxel_correspondence_router",
    "zero_map",
)
FRAME_SHAPE = h15.FRAME_SHAPE
LATENT_SHAPE = h15.LATENT_SHAPE
SUBTOKEN_AXIS_SAMPLES = 4
MIN_MATCHING_FRACTION = 0.75
MIN_APERTURE_SAMPLES = 4
SOURCE_LABEL_MAX_DISTANCE_RGB_PX = 3.0
MAX_RAY_DISTANCE = 56.0
RAY_STEP = 0.06
AIR = {"minecraft:air", "minecraft:void_air"}
PRIMARY_VERSION = 1  # destroyed: the strict de-occlusion seam condition
SAFETY_VERSIONS = (0, 2)
PRIMARY_IMPROVEMENT = 0.05
NONINFERIORITY = 0.02


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def relative(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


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
    with Image.open(path) as image:
        value = np.asarray(image.convert("RGB"), dtype=np.uint8)
    if value.shape != FRAME_SHAPE:
        raise RuntimeError(f"unexpected RGB shape {value.shape}: {path}")
    return value


def _sidecar_block(sidecar: dict[str, Any], world_xyz: np.ndarray) -> tuple[str | None, tuple[int, int, int] | None, str | None]:
    """Look up an integer world voxel in one authoritative H15 sidecar."""
    origin = np.asarray(sidecar["origin_world_xyz"], dtype=np.int64)
    height, width, depth = (int(value) for value in sidecar["shape_yzx"])
    if width != depth:
        raise RuntimeError("P1 expects a square sidecar x/z footprint")
    xyz = np.floor(world_xyz).astype(np.int64)
    local = xyz - origin
    x, y, z = (int(value) for value in local)
    if not (0 <= x < width and 0 <= y < height and 0 <= z < depth):
        if y >= height:
            return None, None, "top_exit_open_sky"
        if y < 0:
            return None, None, "bottom_exit_unresolved"
        return None, None, "side_exit_unresolved"
    index = y * width * depth + z * width + x
    palette_index = int(sidecar["indices"][index])
    return str(sidecar["palette"][palette_index]), tuple(int(v) for v in xyz), None


def _ray_aabb_interval(
        eye: np.ndarray, direction: np.ndarray,
        lo: np.ndarray, hi: np.ndarray,
) -> tuple[float, float] | None:
    """Return the non-negative ray interval through one axis-aligned voxel."""
    inverse = np.where(np.abs(direction) > 1.0e-9, 1.0 / direction, np.inf)
    enter = float(np.maximum.reduce(np.minimum((lo - eye) * inverse, (hi - eye) * inverse)))
    leave = float(np.minimum.reduce(np.maximum((lo - eye) * inverse, (hi - eye) * inverse)))
    if leave < max(enter, 0.0):
        return None
    return max(enter, 0.0), leave


def _first_solid_along(
        sidecar: dict[str, Any], eye: np.ndarray, direction: np.ndarray, *,
        start_distance: float = 0.03, max_distance: float = MAX_RAY_DISTANCE,
) -> tuple[tuple[int, int, int] | None, np.ndarray | None, str]:
    """Conservative CPU ray trace returning the first mapped non-air voxel.

    The returned world point is the exact ray/voxel entrance rather than the
    voxel centre.  This distinction matters for the ground exposed after a
    destruction event: source and query can see the same grass cell at
    different sub-cell locations under a three-degree yaw change.
    """
    direction = np.asarray(direction, dtype=np.float64)
    norm = float(np.linalg.norm(direction))
    if not math.isfinite(norm) or norm <= 1.0e-9:
        return None, None, "invalid_direction"
    direction = direction / norm
    previous: tuple[int, int, int] | None = None
    for distance in np.arange(float(start_distance), float(max_distance), RAY_STEP):
        block, cell, exited = _sidecar_block(sidecar, eye + direction * float(distance))
        if exited is not None:
            return None, None, exited
        if cell == previous:
            continue
        previous = cell
        if block not in AIR:
            if cell is None:
                raise RuntimeError("sidecar returned a solid block without a cell")
            lo = np.asarray(cell, dtype=np.float64)
            interval = _ray_aabb_interval(eye, direction, lo, lo + 1.0)
            if interval is None:
                raise RuntimeError("mapped solid voxel is not intersected by its ray")
            hit_distance = max(float(start_distance), interval[0])
            return cell, eye + direction * hit_distance, "mapped_surface"
    return None, None, "no_exit_or_invalid"


def _ray_target_interval(
        raw_tick: dict[str, Any], eye: np.ndarray, direction: np.ndarray,
) -> tuple[float, float] | None:
    """Exact ray/AABB support, avoiding the convex-hull edge false positives."""
    lo = np.asarray(raw_tick["tracked_voxel"]["block_pos"], dtype=np.float64)
    return _ray_aabb_interval(eye, direction, lo, lo + 1.0)


def _source_label_for(session: Path, source_tick: int, version: int) -> dict[str, Any]:
    """Read the allowed source-side surface label at an exact stable anchor."""
    path = session / "surface_roi.jsonl"
    if not path.is_file():
        raise FileNotFoundError(path)
    matches = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        value = json.loads(line)
        if int(value.get("latest_tick_index", -1)) == int(source_tick):
            matches.append(value)
    if len(matches) != 1:
        raise RuntimeError(f"P1 requires exactly one source surface label at t{source_tick}")
    label = matches[0]
    state = label.get("state", {})
    if int(state.get("object_lifecycle_version", -1)) != int(version):
        raise RuntimeError("P1 source surface label has the wrong lifecycle version")
    if int(label.get("rgb_downscale_factor", 0)) != 2:
        raise RuntimeError("P1 source label RGB downscale contract changed")
    return label


def _source_label_evidence(label: dict[str, Any]) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """Convert immutable framebuffer labels to RGB coordinates and hit cells."""
    factor = int(label["rgb_downscale_factor"])
    points: list[tuple[float, float]] = []
    cells: list[tuple[int, int, int]] = []
    for sample in label.get("samples", []):
        cell = sample.get("hit_block_xyz")
        if (not bool(sample.get("target_cube_support"))
                or not bool(sample.get("hit_valid"))
                or not isinstance(cell, list) or len(cell) != 3):
            continue
        # The ray labels live in framebuffer coordinates while RGB is 2x downsampled.
        x = (float(sample["x_framebuffer_px"]) + 0.5) / factor - 0.5
        y = (float(sample["y_framebuffer_px"]) + 0.5) / factor - 0.5
        points.append((x, y))
        cells.append(tuple(int(value) for value in cell))
    if not points:
        raise RuntimeError("P1 source label has no valid target-aperture surface samples")
    return np.asarray(points, dtype=np.float64), cells


def _project_world_to_source_label(label: dict[str, Any], world_xyz: tuple[float, float, float]) -> tuple[float, float] | None:
    """Project a voxel centre into the recorded source RGB geometry."""
    camera = label.get("camera", {})
    required = {"position", "yaw_deg", "pitch_deg", "vertical_fov_deg"}
    if not required.issubset(camera):
        raise RuntimeError("P1 source surface label camera is incomplete")
    position = np.asarray(camera["position"], dtype=np.float64)
    yaw = math.radians(float(camera["yaw_deg"]))
    pitch = math.radians(float(camera["pitch_deg"]))
    forward = np.asarray((
        -math.sin(yaw) * math.cos(pitch), -math.sin(pitch), math.cos(yaw) * math.cos(pitch)),
        dtype=np.float64)
    right = np.asarray((math.cos(yaw), 0.0, math.sin(yaw)), dtype=np.float64)
    up = np.cross(forward, right)
    up /= np.linalg.norm(up)
    delta = np.asarray(world_xyz, dtype=np.float64) - position
    depth = float(np.dot(delta, forward))
    if depth <= 1.0e-5:
        return None
    height = int(label["rgb_height"])
    width = int(label["rgb_width"])
    tan_v = math.tan(math.radians(float(camera["vertical_fov_deg"])) / 2.0)
    tan_h = tan_v * width / height
    x = width * 0.5 - float(np.dot(delta, right)) / depth / tan_h * width * 0.5
    y = height * 0.5 - float(np.dot(delta, up)) / depth / tan_v * height * 0.5
    if not (0.0 <= x < width and 0.0 <= y < height):
        return None
    return float(x), float(y)


def _source_label_matches_cell(
        label_points: np.ndarray, label_cells: list[tuple[int, int, int]],
        label: dict[str, Any], query_cell: tuple[int, int, int],
        query_world_xyz: tuple[float, float, float],
) -> tuple[bool, str]:
    projected = _project_world_to_source_label(
        label, query_world_xyz)
    if projected is None:
        return False, "source_projection_outside"
    distances = np.linalg.norm(label_points - np.asarray(projected, dtype=np.float64)[None], axis=1)
    nearest = int(np.argmin(distances))
    if float(distances[nearest]) > SOURCE_LABEL_MAX_DISTANCE_RGB_PX:
        return False, "source_label_no_near_sample"
    if label_cells[nearest] != query_cell:
        return False, "source_label_wrong_first_hit"
    return True, "source_label_same_first_hit"


def conservative_correspondence_gate(
        sidecar: dict[str, Any], source_label: dict[str, Any], query_raw: dict[str, Any],
        rgb_mask: np.ndarray, latent_roi: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Return a binary token gate from fixed sub-token voxel correspondence.

    A token is accepted only if sufficiently many samples inside the analytic
    State-Spine aperture agree on their first visible voxel from source and
    query cameras.  Partial/boundary tokens are intentionally discarded rather
    than mixed fractionally in latent space (the P0 diagnostic ruled that out
    as the next direction).
    """
    if tuple(latent_roi.shape) != (1, 1, *LATENT_SHAPE):
        raise ValueError(f"unexpected P1 latent ROI shape: {tuple(latent_roi.shape)}")
    if rgb_mask.shape != FRAME_SHAPE[:2] or not bool(rgb_mask.any()):
        raise ValueError("P1 analytic RGB aperture is invalid")
    if int(sidecar.get("tracked_object_version", -1)) != int(
            query_raw["tracked_voxel"]["object_lifecycle_version"]):
        raise RuntimeError("P1 source sidecar lifecycle mismatches query State Spine")
    if sidecar.get("capture_kind") != "declared_stable_anchor":
        raise RuntimeError("P1 source sidecar is not a declared stable anchor")

    gate = torch.zeros_like(latent_roi)
    candidate_rows = torch.nonzero(latent_roi[0, 0] > 0, as_tuple=False).cpu().tolist()
    offsets = tuple((index + 0.5) / SUBTOKEN_AXIS_SAMPLES
                    for index in range(SUBTOKEN_AXIS_SAMPLES))
    category_counts: dict[str, int] = {}
    source_category_counts: dict[str, int] = {}
    label_points, label_cells = _source_label_evidence(source_label)
    token_rows: list[dict[str, Any]] = []
    total_aperture_samples = 0
    total_matches = 0
    total_nonintersecting = 0
    for row, column in candidate_rows:
        aperture_samples = 0
        matched = 0
        for dy in offsets:
            for dx in offsets:
                x = (float(column) + dx) * FRAME_SHAPE[1] / LATENT_SHAPE[1]
                y = (float(row) + dy) * FRAME_SHAPE[0] / LATENT_SHAPE[0]
                pixel_x = min(FRAME_SHAPE[1] - 1, max(0, int(round(x))))
                pixel_y = min(FRAME_SHAPE[0] - 1, max(0, int(round(y))))
                if not bool(rgb_mask[pixel_y, pixel_x]):
                    continue
                aperture_samples += 1
                eye, direction = point_to_ray(
                    query_raw["player"], float(x), float(y))
                interval = _ray_target_interval(query_raw, eye, direction)
                if interval is None:
                    total_nonintersecting += 1
                    continue
                query_present = bool(query_raw["tracked_voxel"]["present"])
                if query_present:
                    query_cell = tuple(int(value) for value in query_raw["tracked_voxel"]["block_pos"])
                    query_world_xyz = tuple(float(value) + 0.5 for value in query_cell)
                    category = "target_present_exact_ray"
                else:
                    query_cell, query_hit_xyz, category = _first_solid_along(
                        sidecar, eye, direction, start_distance=interval[1] + 0.03)
                category_counts[category] = category_counts.get(category, 0) + 1
                if query_cell is None or (not query_present and query_hit_xyz is None):
                    continue
                if not query_present:
                    query_world_xyz = tuple(float(value) for value in query_hit_xyz)
                source_ok, source_category = _source_label_matches_cell(
                    label_points, label_cells, source_label, query_cell, query_world_xyz)
                source_category_counts[source_category] = (
                    source_category_counts.get(source_category, 0) + 1)
                if source_ok:
                    matched += 1
        fraction = float(matched / aperture_samples) if aperture_samples else 0.0
        accepted = aperture_samples >= MIN_APERTURE_SAMPLES and fraction >= MIN_MATCHING_FRACTION
        if accepted:
            gate[0, 0, row, column] = 1.0
        total_aperture_samples += aperture_samples
        total_matches += matched
        token_rows.append({
            "row": int(row), "column": int(column),
            "aperture_samples": int(aperture_samples),
            "matching_samples": int(matched),
            "matching_fraction": fraction, "accepted": bool(accepted),
        })
    accepted = int(torch.count_nonzero(gate).item())
    if accepted == 0:
        raise RuntimeError("P1 conservative correspondence gate has no trusted token")
    return gate, {
        "subtoken_axis_samples": SUBTOKEN_AXIS_SAMPLES,
        "subtoken_samples_per_token": SUBTOKEN_AXIS_SAMPLES ** 2,
        "minimum_aperture_samples": MIN_APERTURE_SAMPLES,
        "minimum_matching_fraction": MIN_MATCHING_FRACTION,
        "candidate_tokens": len(candidate_rows),
        "accepted_tokens": accepted,
        "accepted_fraction_of_candidates": float(accepted / max(len(candidate_rows), 1)),
        "aperture_samples": int(total_aperture_samples),
        "analytic_hull_samples_not_intersecting_target": int(total_nonintersecting),
        "matching_samples": int(total_matches),
        "matching_fraction_over_aperture": float(
            total_matches / max(total_aperture_samples, 1)),
        "query_ray_categories": category_counts,
        "source_ray_categories": source_category_counts,
        "token_rows": token_rows,
    }


def make_p1_map(
        engine: h15.OasisEngine, spec: dict[str, Any], contract: dict[str, Any], *,
        epsilon_seed: int,
) -> dict[str, Any]:
    """Build all P1 map masks using only Dev-R content and Dev-E metadata."""
    current = h15.make_reference_map(
        engine, spec, contract, epsilon_seed=epsilon_seed, stale=False)
    query_raw = contract["evaluation_ticks"][int(spec["query_tick"])]
    sidecar = read_json(Path(spec["map_source_sidecar"]))
    source_label = _source_label_for(
        contract["reference_session"], int(spec["map_source_tick"]), int(spec["version"]))
    _patch, latent_roi, _support, rgb_mask, _geometry = h15._target_and_support_for(
        engine, query_raw)
    router_binary, geometry_report = conservative_correspondence_gate(
        sidecar, source_label, query_raw, rgb_mask, latent_roi[None, None])
    # Current H15 fractional alpha is preserved inside accepted whole tokens.
    # The router itself introduces no additional fractional latent blending.
    router_mask = current["map_mask"] * router_binary
    current_mass = float(current["map_mask"].sum().detach().cpu())
    router_mass = float(router_mask.sum().detach().cpu())
    if not (0.0 < router_mass <= current_mass + 1.0e-6):
        raise RuntimeError("P1 routed map mass is invalid")
    attenuation = router_mass / max(current_mass, 1.0e-12)
    uniform_mask = current["map_mask"] * attenuation
    return {
        **current,
        "current_mask": current["map_mask"],
        "uniform_mask": uniform_mask,
        "router_mask": router_mask,
        "router_binary": router_binary,
        "rgb_mask": rgb_mask,
        "report": current["report"] | {
            "p1_router": "conservative_binary_voxel_correspondence",
            "current_map_mass": current_mass,
            "router_map_mass": router_mass,
            "uniform_attenuation": attenuation,
            "router_map_active_tokens": int(torch.count_nonzero(router_mask).item()),
            "current_map_active_tokens": int(torch.count_nonzero(current["map_mask"]).item()),
            "uniform_map_active_tokens": int(torch.count_nonzero(uniform_mask).item()),
            **geometry_report,
        },
    }


def _action(engine: h15.OasisEngine, spec: dict[str, Any], contract: dict[str, Any]) -> torch.Tensor:
    return h15.aggregate_controller_action(
        contract["evaluation_ticks"], int(spec["action_start_tick"]), int(spec["query_tick"]),
    ).to(device=engine.device, dtype=torch.float32)


def run_condition(
        engine: h15.OasisEngine, spec: dict[str, Any], contract: dict[str, Any], *,
        condition: str, diffusion_seed: int, epsilon_seed: int,
        frozen: dict[str, Any] | None,
) -> dict[str, Any]:
    if condition not in CONDITIONS:
        raise ValueError(condition)
    engine.base_seed = int(diffusion_seed)
    engine.reset(h15._relative(Path(spec["prompt_rgb"])))
    action = _action(engine, spec, contract)
    p1_map: dict[str, Any] | None = None
    map_report: dict[str, Any] | None = None
    if condition != "frozen_oasis":
        p1_map = make_p1_map(engine, spec, contract, epsilon_seed=epsilon_seed)
        if condition == "current_binary_surface_map":
            mask = p1_map["current_mask"]
        elif condition == "uniform_mass_attenuation":
            mask = p1_map["uniform_mask"]
        elif condition == "voxel_correspondence_router":
            mask = p1_map["router_mask"]
        elif condition == "zero_map":
            mask = torch.zeros_like(p1_map["current_mask"])
        else:
            raise AssertionError(condition)
        engine.set_next_noisy_map_reference(
            p1_map["clean_map"], mask, p1_map["epsilon"],
            strength=h15.MAP_STRENGTH, outside_lock=True)
        map_report = p1_map["report"] | {
            "p1_condition": condition,
            "selected_map_mass": float(mask.sum().detach().cpu()),
            "selected_map_active_tokens": int(torch.count_nonzero(mask).item()),
            "outside_lock_support": "S_map selected mask only",
        }
    result = engine.step(action)
    frame = result["frame"].copy()
    latent = engine.latents[:, -1:].detach().float().cpu().clone()
    if not np.isfinite(frame).all() or not torch.isfinite(latent).all():
        raise RuntimeError(f"P1 {condition} produced non-finite output")
    payload: dict[str, Any] = {
        "frame": frame, "latent": latent,
        "seconds_raw": float(result["seconds_raw"]), "action": action.cpu().tolist(),
        "map": map_report,
        "outside_lock_trace": result.get("outside_lock_step_trace", []),
    }
    if condition in {"current_binary_surface_map", "uniform_mass_attenuation", "voxel_correspondence_router"}:
        if frozen is None:
            raise RuntimeError("P1 map condition requires a paired frozen baseline")
        paired_frame = result.get("paired_baseline_frame")
        paired_latent = result.get("paired_baseline_latent")
        trace = payload["outside_lock_trace"]
        payload |= {
            "paired_baseline_matches_frozen_rgb_bitwise": bool(
                paired_frame is not None and np.array_equal(paired_frame, frozen["frame"])),
            "paired_baseline_matches_frozen_latent_bitwise": bool(
                paired_latent is not None and torch.equal(paired_latent, frozen["latent"])),
            "all_ddim_steps_outside_latent_bitwise": bool(
                len(trace) == 10 and all(
                    entry.get("outside_latent_bitwise_equal") is True for entry in trace)),
        }
        if not all((
                payload["paired_baseline_matches_frozen_rgb_bitwise"],
                payload["paired_baseline_matches_frozen_latent_bitwise"],
                payload["all_ddim_steps_outside_latent_bitwise"],
        )):
            raise RuntimeError("P1 paired outside-lock invariant failed")
    if condition == "zero_map":
        if frozen is None:
            raise RuntimeError("P1 zero map requires its frozen paired baseline")
        payload["zero_map_rgb_bitwise_to_frozen"] = bool(np.array_equal(frame, frozen["frame"]))
        payload["zero_map_latent_bitwise_to_frozen"] = bool(torch.equal(latent, frozen["latent"]))
        if not (payload["zero_map_rgb_bitwise_to_frozen"]
                and payload["zero_map_latent_bitwise_to_frozen"]):
            raise RuntimeError("P1 zero-map neutrality failed")
    return payload


def artifact_paths(output: Path, spec: dict[str, Any], seed_index: int, condition: str) -> tuple[Path, Path]:
    stem = f"s{seed_index}_v{int(spec['version'])}_q{int(spec['query_index']):02d}_{condition}"
    return output / "generated_before_scoring" / f"{stem}.png", output / "latents_before_scoring" / f"{stem}.pt"


def save_result(output: Path, spec: dict[str, Any], *, seed_index: int, condition: str, payload: dict[str, Any]) -> dict[str, Any]:
    frame_path, latent_path = artifact_paths(output, spec, seed_index, condition)
    frame_path.parent.mkdir(parents=True, exist_ok=True)
    latent_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(payload["frame"]).save(frame_path)
    torch.save(payload["latent"], latent_path)
    return {
        "frame_path": relative(frame_path),
        "latent_path": relative(latent_path),
        "frame_sha256": sha256_file(frame_path),
        "latent_sha256": tensor_sha256(payload["latent"]),
        "seconds_raw": float(payload["seconds_raw"]),
        "action": payload["action"], "map": payload.get("map"),
        "paired_baseline_matches_frozen_rgb_bitwise": payload.get("paired_baseline_matches_frozen_rgb_bitwise"),
        "paired_baseline_matches_frozen_latent_bitwise": payload.get("paired_baseline_matches_frozen_latent_bitwise"),
        "all_ddim_steps_outside_latent_bitwise": payload.get("all_ddim_steps_outside_latent_bitwise"),
        "zero_map_rgb_bitwise_to_frozen": payload.get("zero_map_rgb_bitwise_to_frozen"),
        "zero_map_latent_bitwise_to_frozen": payload.get("zero_map_latent_bitwise_to_frozen"),
    }


def train_preflight(output: Path) -> None:
    """Train-only geometry feasibility check; no OASIS/VAE or Dev data."""
    _plan, specs = h15_train.build_pair_specs()
    rows: list[dict[str, Any]] = []
    for spec in specs:
        sidecar = read_json(Path(spec["source_sidecar"]))
        # The authoritative query RGB mask is permitted in Train-only routing
        # QA; it is never a model input in Dev generation.
        rgb_mask = np.asarray(spec["query_mask"], dtype=bool)
        value = torch.from_numpy(rgb_mask.astype(np.float32))[None, None]
        latent_roi = torch.nn.functional.interpolate(value, size=LATENT_SHAPE, mode="area")
        gate, report = conservative_correspondence_gate(
            sidecar, _source_label_for(
                Path(spec["session"]), int(spec["source_tick"]), int(spec["version"])),
            spec["query_raw"], rgb_mask, latent_roi)
        rows.append({
            "pair_id": spec["pair_id"], "scene_id": spec["scene_id"],
            "version": int(spec["version"]), "gate": report,
            "trusted_tokens": int(gate.sum().item()),
        })
    by_version = {
        str(version): [row for row in rows if row["version"] == version]
        for version in (0, 1, 2)
    }
    checks = {
        "exactly_36_train_pairs": len(rows) == 36,
        "all_pairs_have_trusted_tokens": all(row["trusted_tokens"] > 0 for row in rows),
        "each_lifecycle_has_at_least_three_train_scenes": all(
            len({row["scene_id"] for row in values}) == 3 for values in by_version.values()),
        "all_router_fractions_finite": all(math.isfinite(
            float(row["gate"]["matching_fraction_over_aperture"])) for row in rows),
    }
    result = {
        "protocol": PROTOCOL, "stage": "train_only_geometry_preflight",
        "status": "PASS_P1_TRAIN_GEOMETRY_PREFLIGHT" if all(checks.values()) else "NO_GO_P1_TRAIN_GEOMETRY_PREFLIGHT",
        "information_boundary": {
            "train_only": True, "dev_accessed": False, "test_accessed": False,
            "oasis_or_vae_called": False, "training_performed": False,
        },
        "fixed_router": {
            "subtoken_axis_samples": SUBTOKEN_AXIS_SAMPLES,
            "minimum_aperture_samples": MIN_APERTURE_SAMPLES,
            "minimum_matching_fraction": MIN_MATCHING_FRACTION,
            "decision": "binary token gate; no fractional visibility alpha",
        },
        "rows": rows, "checks": checks,
    }
    write_json(output / "train_geometry_preflight.json", result)
    print(json.dumps({"status": result["status"], "checks": checks}, ensure_ascii=False), flush=True)
    if not all(checks.values()):
        raise RuntimeError("P1 Train-only geometry preflight failed; Dev generation is not allowed")


def generate(output: Path) -> None:
    if (output / "generation_manifest.json").exists() or (output / "generated_before_scoring").exists():
        raise RuntimeError(f"P1 generation output already exists; do not overwrite: {output}")
    preflight_path = output / "train_geometry_preflight.json"
    if not preflight_path.is_file() or read_json(preflight_path).get("status") != "PASS_P1_TRAIN_GEOMETRY_PREFLIGHT":
        raise RuntimeError("run P1 --stage train-preflight successfully before Dev generation")
    contract = h15.assert_raw_contract()
    specs = h15.query_specs(contract)
    output.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    engine: h15.OasisEngine | None = None
    started = time.perf_counter()
    try:
        engine = h15.make_engine(checkpoint=None)
        for seed_index, diffusion_seed in enumerate(h15.DIFFUSION_SEEDS):
            for spec in specs:
                epsilon_seed = h15.MAP_EPSILON_SEED + seed_index * 100_000 + int(spec["query_index"])
                frozen = run_condition(
                    engine, spec, contract, condition="frozen_oasis",
                    diffusion_seed=diffusion_seed, epsilon_seed=epsilon_seed, frozen=None)
                frozen_pair = {"frame": frozen["frame"], "latent": frozen["latent"]}
                conditions: dict[str, dict[str, Any]] = {
                    "frozen_oasis": save_result(
                        output, spec, seed_index=seed_index, condition="frozen_oasis", payload=frozen),
                }
                for condition in CONDITIONS[1:]:
                    result = run_condition(
                        engine, spec, contract, condition=condition,
                        diffusion_seed=diffusion_seed, epsilon_seed=epsilon_seed, frozen=frozen_pair)
                    conditions[condition] = save_result(
                        output, spec, seed_index=seed_index, condition=condition, payload=result)
                rows.append({
                    "seed_index": seed_index, "diffusion_seed": int(diffusion_seed),
                    "spec": h15._serialized_spec(spec), "conditions": conditions,
                })
                print(json.dumps({
                    "phase": "p1_generated_before_scoring", "seed_index": seed_index,
                    "version": spec["version"], "query_tick": spec["query_tick"],
                }, ensure_ascii=False), flush=True)
    finally:
        h15.release_engine(engine)
    manifest = {
        "protocol": PROTOCOL,
        "status": "PASS_P1_DEV_GENERATION_COMPLETE_AWAITING_CPU_SCORING",
        "generated_rows": len(rows), "conditions": list(CONDITIONS),
        "fixed_diffusion_seeds": list(h15.DIFFUSION_SEEDS),
        "elapsed_seconds": float(time.perf_counter() - started),
        "router_configuration": {
            "subtoken_axis_samples": SUBTOKEN_AXIS_SAMPLES,
            "minimum_aperture_samples": MIN_APERTURE_SAMPLES,
            "minimum_matching_fraction": MIN_MATCHING_FRACTION,
            "map_sampler": "DDIM10 all steps; strength=1.0; selected-mask outside lock",
        },
        "information_boundary": {
            "dev_r_rgb_opened_as_prompt_or_reference_only": True,
            "dev_e_rgb_opened": False, "dev_e_rgb_vae_encoded": False,
            "dev_e_rgb_used_for_inference_or_router_selection": False,
            "dev_e_surface_labels_or_sidecars_used": False,
            "test_accessed": False, "visual_coupler_enabled": False,
            "training_performed": False,
        },
        "rows": rows,
    }
    write_json(output / "generation_manifest.json", manifest)
    print(json.dumps({"status": manifest["status"], "rows": len(rows)}, ensure_ascii=False), flush=True)


def _root_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _load_latent(path: Path) -> torch.Tensor:
    latent = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(latent, torch.Tensor) or tuple(latent.shape) != (1, 1, 16, 18, 32):
        raise RuntimeError(f"P1 latent has unexpected shape: {path}")
    return latent


def _require_generation_manifest(output: Path) -> dict[str, Any]:
    path = output / "generation_manifest.json"
    if not path.is_file():
        raise FileNotFoundError("P1 scoring requires a complete generation manifest")
    manifest = read_json(path)
    boundary = manifest.get("information_boundary", {})
    if (manifest.get("protocol") != PROTOCOL
            or manifest.get("status") != "PASS_P1_DEV_GENERATION_COMPLETE_AWAITING_CPU_SCORING"
            or tuple(manifest.get("conditions", ())) != CONDITIONS
            or tuple(manifest.get("fixed_diffusion_seeds", ())) != h15.DIFFUSION_SEEDS
            or any(boundary.get(key) is not False for key in (
                "dev_e_rgb_opened", "dev_e_rgb_vae_encoded",
                "dev_e_rgb_used_for_inference_or_router_selection",
                "dev_e_surface_labels_or_sidecars_used", "test_accessed"))):
        raise RuntimeError("P1 generation manifest violates the information boundary")
    return manifest


def _load_generated(output: Path, contract: dict[str, Any], specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    manifest = _require_generation_manifest(output)
    expected = {(seed_index, int(spec["query_index"])): spec
                for seed_index in range(len(h15.DIFFUSION_SEEDS)) for spec in specs}
    rows = manifest.get("rows", [])
    if len(rows) != len(expected):
        raise RuntimeError("P1 manifest has an incomplete fixed condition grid")
    result: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for saved in rows:
        key = (int(saved["seed_index"]), int(saved["spec"]["query_index"]))
        spec = expected.get(key)
        if spec is None or key in seen or set(saved.get("conditions", {})) != set(CONDITIONS):
            raise RuntimeError(f"P1 unexpected/incomplete generated row: {key}")
        seen.add(key)
        frames, latents = {}, {}
        for condition in CONDITIONS:
            item = saved["conditions"][condition]
            frame_path = _root_path(item["frame_path"])
            latent_path = _root_path(item["latent_path"])
            if sha256_file(frame_path) != item["frame_sha256"]:
                raise RuntimeError(f"P1 RGB hash mismatch: {key}/{condition}")
            frames[condition] = load_rgb(frame_path)
            latents[condition] = _load_latent(latent_path)
            if tensor_sha256(latents[condition]) != item["latent_sha256"]:
                raise RuntimeError(f"P1 latent hash mismatch: {key}/{condition}")
        raw_tick = contract["evaluation_ticks"][int(spec["query_tick"])]
        rgb_u8, geometry = cube_mask(raw_tick)
        if not geometry.get("visible") or geometry.get("bbox") is None:
            raise RuntimeError(f"P1 query State-Spine projection invalid: {key}")
        result.append({
            "seed_index": key[0], "diffusion_seed": int(saved["diffusion_seed"]),
            "spec": spec, "saved": saved, "frames": frames, "latents": latents,
            "rgb_mask": rgb_u8.astype(bool),
        })
    if set(expected) != seen:
        raise RuntimeError("P1 missing expected generated rows")
    return result


def _mean(values: list[float | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    return float(np.mean(present)) if present else None


def _summary(rows: list[dict[str, Any]], condition: str) -> dict[str, Any]:
    result: dict[str, Any] = {"frames": len(rows)}
    for name in rows[0]["metrics"][condition]:
        if name.endswith("_pixels"):
            continue
        result[f"{name}_mean"] = _mean([row["metrics"][condition][name] for row in rows])
    return result


def _paired_summary(rows: list[dict[str, Any]], condition: str) -> dict[str, Any]:
    result: dict[str, Any] = {"frames": len(rows)}
    for name in rows[0]["paired"][condition]:
        result[f"{name}_mean"] = _mean([row["paired"][condition][name] for row in rows])
    return result


def _direction(rows: list[dict[str, Any]], condition: str, metric: str) -> dict[str, Any]:
    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(int(row["spec"]["query_index"]), []).append(row)
    values: list[dict[str, Any]] = []
    for index, group in sorted(grouped.items()):
        if len(group) != len(h15.DIFFUSION_SEEDS):
            raise RuntimeError("P1 incomplete seed group")
        baseline = _mean([item["metrics"]["current_binary_surface_map"][metric] for item in group])
        candidate = _mean([item["metrics"][condition][metric] for item in group])
        if baseline is None or candidate is None:
            continue
        values.append({
            "query_index": index, "baseline": baseline, "candidate": candidate,
            "relative_reduction": float((baseline - candidate) / max(baseline, 1.0e-12)),
        })
    return {
        "queries": values,
        "mean_relative_reduction": float(np.mean([v["relative_reduction"] for v in values])) if values else None,
        "improved_query_count": int(sum(v["relative_reduction"] > 0.0 for v in values)),
        "query_count": len(values),
    }


def _contact_sheet(output: Path, rows: list[dict[str, Any]]) -> Path:
    labels = ("Dev-E target", "Frozen", "Current map", "Uniform mass", "Voxel router")
    width, height, heading = 160, 90, 22
    canvas = Image.new("RGB", (width * len(labels), heading + height * len(rows)), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 4), "P1 DEV (projection-defined): target / frozen / current / mass control / voxel router", fill="black")
    for row_index, row in enumerate(rows):
        images = (
            Image.fromarray(row["target"]),
            Image.fromarray(row["frames"]["frozen_oasis"]),
            Image.fromarray(row["frames"]["current_binary_surface_map"]),
            Image.fromarray(row["frames"]["uniform_mass_attenuation"]),
            Image.fromarray(row["frames"]["voxel_correspondence_router"]),
        )
        y = heading + row_index * height
        for column, image in enumerate(images):
            canvas.paste(image.resize((width, height)), (column * width, y))
        draw.text((3, y + 3), f"s{row['seed_index']} v{row['spec']['version']} q{row['spec']['query_index']}", fill="white")
    path = output / "p1_visibility_router_dev_contact.png"
    canvas.save(path)
    return path


def _write_research_note(output: Path, report: dict[str, Any]) -> None:
    checks = report["checks"]
    status = report["status"]
    v1 = report["aggregate"]["1"]
    current = v1["current_binary_surface_map"]
    router = v1["voxel_correspondence_router"]
    reduction = (current["rgb_inner_0_5_mae_mean"] - router["rgb_inner_0_5_mae_mean"]) / max(
        current["rgb_inner_0_5_mae_mean"], 1.0e-12)
    text = f"""# P1 conservative voxel-correspondence router — result

Date: 2026-08-25
Status: `{status}`

## Fixed hypothesis

The H15 map's coarse centre-ray surface gate may transport reference evidence
through partially visible or source-occluded latent tokens. P1 changes only the
map support: a token is transported only when at least 75% of its fixed 4×4
analytic-aperture samples reach the same first solid voxel from the selected
Dev-R source camera and the Dev-E State-Spine query camera. Partial tokens are
left to frozen OASIS; no Visual Coupler or learnable parameter is active.

## Boundary and scope

- Dev-R RGB/reference sidecars and Dev-E nonvisual camera/state metadata were
  allowed during generation.
- Dev-E RGB was opened only after all `{len(report['rows'])}` rows and all
  conditions were written and hashed.
- This is a reused fixed-scene development diagnostic, not a sealed Test,
  generalization, continuous-rollout, or learned-memory result.
- OASIS and VAE stayed frozen; Visual Coupler was disabled.

## Main destroyed-state result

Current-map inner 0–5px MAE: `{current['rgb_inner_0_5_mae_mean']:.6f}`
Voxel-router inner 0–5px MAE: `{router['rgb_inner_0_5_mae_mean']:.6f}`
Relative reduction: `{reduction * 100.0:+.2f}%`

The pre-registered gate required at least 5% improvement in destroyed inner
boundary MAE for at least 3/4 seed-averaged yaw queries, no more than 2%
degradation of intact/placed ROI and inner-boundary error, far-outside paired
change at most 1/255, and every implementation/locality control to pass.

## Decision

`{status}`.  Full machine-readable metrics, controls, and per-query rows are
in `{relative(output / 'report.json')}`.  The visual comparison is
`{relative(output / 'p1_visibility_router_dev_contact.png')}`.
"""
    path = ROOT / "research" / "STATE_SPINE_P1_VISIBILITY_ROUTER_RESULT_2026-08-25.md"
    path.write_text(text, encoding="utf-8")


def score(output: Path) -> None:
    report_path = output / "report.json"
    if report_path.exists():
        raise RuntimeError("P1 report already exists; preserve the completed result")
    started = time.perf_counter()
    contract = h15.assert_raw_contract()
    specs = h15.query_specs(contract)
    generated = _load_generated(output, contract, specs)
    scored: list[dict[str, Any]] = []
    for row in generated:
        target_path = Path(row["spec"]["evaluation_target_rgb_scoring_only"])
        # This is deliberately the first Dev-E RGB open, after every generated
        # condition and manifest hash has been written.
        target = load_rgb(target_path)
        metrics = {condition: frame_metrics(row["frames"][condition], target, row["rgb_mask"])
                   for condition in CONDITIONS}
        paired = {
            condition: paired_change_metrics(
                row["frames"][condition], row["frames"]["current_binary_surface_map"], row["rgb_mask"])
            for condition in CONDITIONS if condition != "current_binary_surface_map"
        }
        zero = {
            "rgb_bitwise_to_frozen": bool(np.array_equal(
                row["frames"]["zero_map"], row["frames"]["frozen_oasis"])),
            "latent_bitwise_to_frozen": bool(torch.equal(
                row["latents"]["zero_map"], row["latents"]["frozen_oasis"])),
        }
        scored.append({
            **row, "target": target, "target_path_dev_e_scoring_only": relative(target_path),
            "metrics": metrics, "paired": paired, "zero_map_neutrality": zero,
        })
        print(json.dumps({"phase": "p1_scored", "seed_index": row["seed_index"],
                          "query_index": row["spec"]["query_index"]}, ensure_ascii=False), flush=True)

    aggregate: dict[str, Any] = {}
    directional: dict[str, Any] = {}
    for version in (0, 1, 2):
        rows = [row for row in scored if int(row["spec"]["version"]) == version]
        aggregate[str(version)] = {
            condition: _summary(rows, condition) for condition in CONDITIONS
        }
        aggregate[str(version)]["paired_vs_current_binary_surface_map"] = {
            condition: _paired_summary(rows, condition)
            for condition in CONDITIONS if condition != "current_binary_surface_map"
        }
        directional[str(version)] = {
            "router_inner_0_5": _direction(rows, "voxel_correspondence_router", "rgb_inner_0_5_mae"),
            "router_roi": _direction(rows, "voxel_correspondence_router", "rgb_roi_mae"),
            "uniform_inner_0_5": _direction(rows, "uniform_mass_attenuation", "rgb_inner_0_5_mae"),
        }

    implementation_checks = {
        "manifest_preserves_dev_e_generation_boundary": True,
        "test_not_accessed": True,
        "visual_coupler_disabled": True,
        "all_current_uniform_router_paired_baselines_match_frozen_rgb": all(
            row["saved"]["conditions"][condition].get("paired_baseline_matches_frozen_rgb_bitwise") is True
            for row in scored for condition in (
                "current_binary_surface_map", "uniform_mass_attenuation", "voxel_correspondence_router")),
        "all_current_uniform_router_paired_baselines_match_frozen_latent": all(
            row["saved"]["conditions"][condition].get("paired_baseline_matches_frozen_latent_bitwise") is True
            for row in scored for condition in (
                "current_binary_surface_map", "uniform_mass_attenuation", "voxel_correspondence_router")),
        "all_current_uniform_router_lock_outside_latent_bitwise": all(
            row["saved"]["conditions"][condition].get("all_ddim_steps_outside_latent_bitwise") is True
            for row in scored for condition in (
                "current_binary_surface_map", "uniform_mass_attenuation", "voxel_correspondence_router")),
        "zero_map_equals_frozen_rgb_and_latent": all(
            row["zero_map_neutrality"]["rgb_bitwise_to_frozen"]
            and row["zero_map_neutrality"]["latent_bitwise_to_frozen"] for row in scored),
    }
    checks: dict[str, bool] = dict(implementation_checks)
    primary = aggregate[str(PRIMARY_VERSION)]
    current = primary["current_binary_surface_map"]
    router = primary["voxel_correspondence_router"]
    primary_relative = float((current["rgb_inner_0_5_mae_mean"] - router["rgb_inner_0_5_mae_mean"])
                             / max(current["rgb_inner_0_5_mae_mean"], 1.0e-12))
    primary_direction = directional[str(PRIMARY_VERSION)]["router_inner_0_5"]
    checks["v1_destroyed_inner_boundary_improves_ge_5pct_vs_current"] = primary_relative >= PRIMARY_IMPROVEMENT
    checks["v1_destroyed_inner_boundary_improves_at_least_3_of_4_yaws"] = (
        primary_direction["improved_query_count"] >= 3 and primary_direction["query_count"] == 4)
    for version in SAFETY_VERSIONS:
        baseline = aggregate[str(version)]["current_binary_surface_map"]
        candidate = aggregate[str(version)]["voxel_correspondence_router"]
        for metric, label in (("rgb_roi_mae_mean", "roi"), ("rgb_inner_0_5_mae_mean", "inner")):
            relative_change = float((baseline[metric] - candidate[metric]) / max(baseline[metric], 1.0e-12))
            checks[f"v{version}_{label}_not_worse_than_current_by_2pct"] = relative_change >= -NONINFERIORITY
    far_outside = [
        row["paired"]["voxel_correspondence_router"]["far_outside_paired_change_mae"]
        for row in scored
    ]
    checks["router_far_outside_paired_change_le_1_over_255"] = bool(
        max(float(value) for value in far_outside) <= OUTSIDE_LIMIT + 1.0e-12)
    status = ("PASS_P1_CONSERVATIVE_VOXEL_ROUTER_DEV_GATE" if all(checks.values())
              else "NO_GO_P1_CONSERVATIVE_VOXEL_ROUTER_DEV_GATE")
    contact = _contact_sheet(output, scored)
    report = {
        "protocol": PROTOCOL, "status": status,
        "scope": "reused fixed-scene H15 Dev-R/Dev-E endpoint diagnostic; not sealed Test/generalization",
        "elapsed_seconds_scoring": float(time.perf_counter() - started),
        "rows": scored,
        "aggregate": aggregate, "directional_seed_averaged_by_query": directional,
        "checks": checks,
        "pre_registered_gate": {
            "primary": "v1 destroyed inner 0-5px MAE >=5% lower than current map, >=3/4 yaw queries",
            "safety": "v0/v2 ROI and inner MAE no worse than 2%; max far-outside paired change <=1/255",
            "router": "binary correspondence gate, 4x4 fixed samples, >=75% source/query first-hit agreement",
        },
        "information_boundary": {
            "dev_e_rgb_opened_only_after_complete_generation": True,
            "dev_e_rgb_vae_encoded": False, "dev_e_rgb_used_for_inference_or_selection": False,
            "dev_e_surface_labels_or_sidecars_used_for_inference": False,
            "test_accessed": False, "visual_coupler_enabled": False, "training_performed": False,
        },
        "artifact": relative(contact),
    }
    # Do not store the in-memory target image in JSON; all remaining row values
    # are metadata, metrics, paths and generated artifacts.
    for row in report["rows"]:
        row.pop("target", None)
        row.pop("frames", None)
        row.pop("latents", None)
        row.pop("rgb_mask", None)
        # The in-memory spec intentionally carries Paths/tensors during
        # generation and scoring.  Reuse H15's explicit serializer rather
        # than relying on a lossy generic JSON encoder.
        row["spec"] = h15._serialized_spec(row["spec"])
    write_json(report_path, report)
    _write_research_note(output, report)
    print(json.dumps({"status": status, "checks": checks, "artifact": relative(contact)}, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("train-preflight", "generate", "score"), required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    if args.stage == "train-preflight":
        output.mkdir(parents=True, exist_ok=True)
        if (output / "train_geometry_preflight.json").exists():
            raise RuntimeError("P1 train preflight already exists; preserve it")
        train_preflight(output)
    elif args.stage == "generate":
        generate(output)
    else:
        score(output)


if __name__ == "__main__":
    main()
